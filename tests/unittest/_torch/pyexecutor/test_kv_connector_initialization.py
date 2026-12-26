# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kv_connector_module
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    KvCacheConnectorSchedulerOutputRequest,
    KvCacheConnectorShutdownIncomplete,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_cache_v2_module
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
    CppMambaHybridCacheManager,
    MambaCacheManager,
    MixedMambaHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, CacheTier, SsmLayerConfig

pytestmark = pytest.mark.cpu_only

RECURRENT_STATE_REJECTION = "not supported with Mamba / hybrid linear-attention"


def _connector(
    *,
    capacity_only: bool = False,
    enable_attention_dp: bool = False,
    speculative_prefill_only: bool = False,
) -> Mock:
    manager = Mock(
        capacity_only=capacity_only,
        enable_attention_dp=enable_attention_dp,
        speculative_prefill_only=speculative_prefill_only,
        reports_failed_loads=False,
    )
    manager.refuses.return_value = False
    return manager


def _connector_executor(
    kv_cache_manager: Mock,
    *,
    capacity_only: bool = False,
    connector: Mock | None = None,
    max_draft_len: int = 0,
    draft_kv_cache_manager: Mock | None = None,
) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = (
        _connector(capacity_only=capacity_only, enable_attention_dp=False)
        if connector is None
        else connector
    )
    executor.kv_cache_transceiver = None
    executor.dist = SimpleNamespace(pp_size=1, cp_size=1)
    executor.max_beam_width = 1
    executor.max_draft_len = max_draft_len
    executor.draft_kv_cache_manager = draft_kv_cache_manager
    executor.enable_attention_dp = False
    executor.llm_args = SimpleNamespace(kv_cache_config=None, scheduler_config=None)
    executor.kv_cache_manager = kv_cache_manager
    executor.model_engine = Mock()
    executor.model_engine.model.named_modules.return_value = []
    return executor


def _v2_cache(*layer_types: type, tier: CacheTier = CacheTier.GPU_MEM) -> Mock:
    cache = Mock(spec=KVCacheManagerV2, enable_block_reuse=True)
    cache.impl = SimpleNamespace(
        init_config=SimpleNamespace(
            cache_tiers=[SimpleNamespace(tier=tier)],
            layers=[Mock(spec=layer_type) for layer_type in layer_types],
        )
    )
    return cache


@pytest.mark.parametrize("windows", [(None,), (64,), (64, None), (32, 64, None)])
@pytest.mark.parametrize("capacity_only", [False, True])
def test_v2_connector_registers_layer_groups(
    monkeypatch: pytest.MonkeyPatch, windows: tuple[int | None, ...], capacity_only: bool
) -> None:
    executor = _connector_executor(_v2_cache(AttentionLayerConfig), capacity_only=capacity_only)
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=window) for window in windows])
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: layout,
    )

    connector = executor.kv_connector_manager
    executor._maybe_init_kv_connector_manager()
    connector.reject_flat_only_scheduler.assert_called_once_with(len(windows))
    connector.worker.register_kv_cache_layout.assert_called_once_with(layout)
    connector.warn_flat_scheduler_under_swa.assert_called_once_with(
        windows[0] if len(windows) == 1 else None
    )
    connector.wait_for_initialization.assert_called_once()


def test_admission_query_is_checked_during_connector_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    executor = object.__new__(PyExecutor)
    connector = Mock(capacity_only=False, enable_attention_dp=False)
    # Real values: a Mock auto-attribute would answer truthily.
    connector.admission_query_capable = True
    connector.prefix_reservations_enabled = False
    connector.speculative_prefill_only = False
    executor.kv_connector_manager = connector
    executor.kv_cache_transceiver = None
    executor.dist = SimpleNamespace(pp_size=1, cp_size=1)
    executor.max_beam_width = 1
    executor.max_draft_len = 0
    executor.enable_attention_dp = False
    executor.llm_args = SimpleNamespace(kv_cache_config=None, scheduler_config=None)
    executor._kv_connector_config = SimpleNamespace(
        admission_query=SimpleNamespace(max_uncharged_parks=0)
    )
    executor.disable_overlap_scheduler = True
    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.chunking_enabled = True
    executor.scheduler = scheduler
    executor.kv_cache_manager = _v2_cache(AttentionLayerConfig)
    executor.model_engine = Mock()
    executor.model_engine.model.named_modules.return_value = []
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=None)])
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: layout,
    )
    info = Mock()
    monkeypatch.setattr(py_executor_module.logger, "info", info)

    executor._maybe_init_kv_connector_manager()

    assert any("admission_query is on" in call.args[0] for call in info.call_args_list)
    connector.wait_for_initialization.assert_called_once()


@pytest.mark.parametrize("tier", [CacheTier.GPU_MEM, CacheTier.HOST_MEM])
@pytest.mark.parametrize("capacity_only", [False, True])
def test_v2_connector_rejects_a_cache_with_state_layers(
    tier: CacheTier, capacity_only: bool
) -> None:
    # The cache is a plain KVCacheManagerV2: its layout, not its class, is asked.
    executor = _connector_executor(
        _v2_cache(AttentionLayerConfig, SsmLayerConfig, tier=tier), capacity_only=capacity_only
    )

    with pytest.raises(NotImplementedError, match=RECURRENT_STATE_REJECTION):
        executor._maybe_init_kv_connector_manager()

    executor.kv_connector_manager.wait_for_initialization.assert_not_called()


@pytest.mark.parametrize("accepts", [False, True])
def test_v2_connector_keeps_a_host_tier_only_when_it_accepts_one(
    monkeypatch: pytest.MonkeyPatch, accepts: bool
) -> None:
    connector = _connector()
    connector.accepts_cache_tiers_below_gpu = accepts
    cache = _v2_cache(AttentionLayerConfig)
    cache.impl.init_config.cache_tiers.append(SimpleNamespace(tier=CacheTier.HOST_MEM))
    executor = _connector_executor(cache, connector=connector)
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=None)])
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: layout,
    )
    calls = []
    connector.worker.bind_kv_cache_manager.side_effect = lambda m: calls.append(("bind", m))
    connector.worker.register_kv_cache_layout.side_effect = lambda layout: calls.append(
        ("layout", layout)
    )

    if accepts:
        executor._maybe_init_kv_connector_manager()
        # The worker has the manager before its layout is registered.
        assert calls == [("bind", cache), ("layout", layout)]
    else:
        with pytest.raises(NotImplementedError, match="cache tiers below GPU"):
            executor._maybe_init_kv_connector_manager()
        assert calls == []


def test_a_connector_that_accepts_a_host_tier_still_needs_block_reuse() -> None:
    connector = _connector()
    connector.accepts_cache_tiers_below_gpu = True
    cache = _v2_cache(AttentionLayerConfig, tier=CacheTier.HOST_MEM)
    cache.enable_block_reuse = False
    executor = _connector_executor(cache, connector=connector)

    with pytest.raises(NotImplementedError, match="block reuse"):
        executor._maybe_init_kv_connector_manager()


@pytest.mark.parametrize(
    "manager_cls", [CppMambaHybridCacheManager, MixedMambaHybridCacheManager, MambaCacheManager]
)
def test_v1_connector_rejects_recurrent_managers(manager_cls: type) -> None:
    executor = _connector_executor(Mock(spec=manager_cls, is_vswa=False))

    with pytest.raises(NotImplementedError, match=RECURRENT_STATE_REJECTION):
        executor._maybe_init_kv_connector_manager()

    executor.kv_connector_manager.wait_for_initialization.assert_not_called()


def _speculative_connector_executor(
    monkeypatch: pytest.MonkeyPatch,
    connector: Mock,
    *,
    max_draft_len: int,
    draft_kv_cache_manager: Mock | None = None,
    kv_cache_manager: Mock | None = None,
) -> tuple[PyExecutor, SimpleNamespace]:
    """The executor shell of `test_v2_connector_registers_layer_groups`, with a draft."""
    executor = _connector_executor(
        _v2_cache(AttentionLayerConfig) if kv_cache_manager is None else kv_cache_manager,
        connector=connector,
        max_draft_len=max_draft_len,
        draft_kv_cache_manager=draft_kv_cache_manager,
    )
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=None)])
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: layout,
    )
    return executor, layout


@pytest.mark.parametrize(
    "max_draft_len,speculative_prefill_only,separate_draft_cache,error",
    [
        pytest.param(1, False, False, "speculative decoding", id="refused"),
        pytest.param(1, True, False, None, id="speculative-prefill"),
        pytest.param(1, True, True, "share the target KV cache", id="separate-draft-cache"),
        pytest.param(0, False, False, None, id="no-speculation"),
    ],
)
def test_v2_connector_speculative_decoding_guard(
    monkeypatch: pytest.MonkeyPatch,
    max_draft_len: int,
    speculative_prefill_only: bool,
    separate_draft_cache: bool,
    error: str | None,
) -> None:
    connector = _connector(
        capacity_only=False,
        enable_attention_dp=False,
        speculative_prefill_only=speculative_prefill_only,
    )
    executor, layout = _speculative_connector_executor(
        monkeypatch,
        connector,
        max_draft_len=max_draft_len,
        draft_kv_cache_manager=Mock() if separate_draft_cache else None,
    )

    if error is not None:
        with pytest.raises(NotImplementedError, match=error):
            executor._maybe_init_kv_connector_manager()
        connector.worker.register_kv_cache_layout.assert_not_called()
    else:
        executor._maybe_init_kv_connector_manager()
        connector.worker.register_kv_cache_layout.assert_called_once_with(layout)
        connector.wait_for_initialization.assert_called_once()


@pytest.mark.parametrize(
    "use_v2,connector_mode,num_groups,with_retention,rejected",
    [
        pytest.param(True, "transfer", 2, True, True, id="grouped-retention"),
        pytest.param(True, "transfer", 3, True, True, id="three-group-retention"),
        pytest.param(True, "transfer", 2, False, False, id="grouped-no-retention"),
        pytest.param(True, "capacity", 2, True, False, id="capacity-retention"),
        pytest.param(True, None, 2, True, False, id="native-grouped-retention"),
        pytest.param(True, "transfer", 1, True, False, id="single-group-retention"),
        pytest.param(False, "transfer", 1, True, False, id="v1-retention"),
    ],
)
def test_connector_retention_request_validation(
    use_v2: bool,
    connector_mode: str | None,
    num_groups: int,
    with_retention: bool,
    rejected: bool,
) -> None:
    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = use_v2
    executor.model_engine = SimpleNamespace(_dspark_confidence_enabled=False)
    executor.kv_connector_manager = (
        None if connector_mode is None else _connector(capacity_only=connector_mode == "capacity")
    )
    executor.kv_cache_manager = SimpleNamespace(
        num_pools=num_groups, validate_completion_capacity=Mock()
    )
    executor.kv_cache_transceiver = None
    executor._configure_csa2_remote_tail = Mock()
    executor._validate_token_id_range = Mock()
    executor._validate_request_budget = Mock()
    executor._validate_token_id_range = Mock()
    executor._validate_embedding_bias = Mock()
    executor.sampler = Mock()
    request = SimpleNamespace(
        kv_cache_retention_config=KvCacheRetentionConfig([]) if with_retention else None,
        py_disaggregated_params=None,
        sampling_config=None,
        raise_if_validation_failed=Mock(),
    )

    if rejected:
        with pytest.raises(ValueError, match="retention.*multiple layer groups"):
            executor._validate_request(request)
    else:
        executor._validate_request(request)
        executor.sampler.validate_request.assert_called_once_with(request)


def test_single_group_priorities_follow_new_page_ordinals() -> None:
    manager = Mock(spec=KVCacheManagerV2)
    manager.tokens_per_block = 16
    cache = Mock()
    manager.kv_cache_map = {7: cache}
    manager.get_page_indices_by_layer_group.return_value = [[12, 4]]
    cache.get_page_priorities.return_value = [80, 10]
    req = Mock(
        request_id=7,
        py_request_id=7,
        state=LlmRequestState.CONTEXT_INIT,
        context_current_position=0,
        context_remaining_length=64,
        context_chunk_size=64,
        kv_cache_retention_config=KvCacheRetentionConfig([]),
        cache_salt=None,
    )
    req.get_tokens.return_value = list(range(64))
    tracker = KvCacheConnectorSchedulerOutputRequest()

    first = tracker.update_and_build_data(req, manager)
    assert first.new_block_ids == [12, 4]
    assert first.priorities == [80, 10]

    manager.get_page_indices_by_layer_group.return_value = [[12, 4, 9]]
    cache.get_page_priorities.return_value = [80, 10, 20]
    second = tracker.update_and_build_data(req, manager)
    assert second.new_block_ids == [9]
    assert second.priorities == [20]

    cache.get_page_priorities.reset_mock()
    unchanged = tracker.update_and_build_data(req, manager)
    assert unchanged.new_block_ids == []
    assert unchanged.priorities == []
    cache.get_page_priorities.assert_not_called()


def test_a_page_is_reported_once_every_row_of_its_block_is_computed() -> None:
    """Pages past a chunk (a drafter's lookahead) or half computed by it wait for a later chunk."""
    manager = Mock(spec=KVCacheManagerV2)
    manager.tokens_per_block = 64
    req = Mock(
        request_id=7,
        py_request_id=7,
        state=LlmRequestState.CONTEXT_INIT,
        context_current_position=0,
        context_remaining_length=129,
        context_chunk_size=64,
        kv_cache_retention_config=None,
        cache_salt=None,
    )
    req.get_tokens.return_value = list(range(129))
    tracker = KvCacheConnectorSchedulerOutputRequest()

    # The first chunk computes block 0; the lookahead already gave block 1 a page.
    manager.get_page_indices_by_layer_group.return_value = [[4, 5]]
    assert tracker.update_and_build_data(req, manager).new_block_ids == [4]

    req.context_current_position, req.context_remaining_length = 64, 65
    manager.get_page_indices_by_layer_group.return_value = [[4, 5, 6]]
    assert tracker.update_and_build_data(req, manager).new_block_ids == [5]

    # The last chunk completes the prompt, including its partial final block.
    req.context_current_position, req.context_remaining_length = 128, 1
    assert tracker.update_and_build_data(req, manager).new_block_ids == [6]


def test_a_chunk_that_ends_inside_a_block_reports_only_the_blocks_it_completed() -> None:
    """A local match backed off by one token makes a chunk end one row short of block 1."""
    manager = Mock(spec=KVCacheManagerV2)
    manager.tokens_per_block = 64
    req = Mock(
        request_id=7,
        py_request_id=7,
        state=LlmRequestState.CONTEXT_INIT,
        context_current_position=63,
        context_remaining_length=4 * 64 - 63,
        context_chunk_size=64,
        kv_cache_retention_config=None,
        cache_salt=None,
    )
    req.get_tokens.return_value = list(range(4 * 64))
    tracker = KvCacheConnectorSchedulerOutputRequest()

    # The chunk computes rows 63..126; row 127 of block 1 has yet to run.
    manager.get_page_indices_by_layer_group.return_value = [[4, 5, 6]]
    assert tracker.update_and_build_data(req, manager).new_block_ids == [4]

    req.context_current_position, req.context_remaining_length = 127, 4 * 64 - 127
    manager.get_page_indices_by_layer_group.return_value = [[4, 5, 6, 7]]
    assert tracker.update_and_build_data(req, manager).new_block_ids == [5]


def test_a_connector_start_up_that_leaves_memory_registered_retains_the_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _connector_executor(_v2_cache(AttentionLayerConfig))
    executor._kv_connector_failed = False
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
    )
    monkeypatch.setattr(py_executor_module, "_failed_kv_connector_executors", {})
    executor.kv_connector_manager.worker.register_kv_cache_layout.side_effect = (
        KvCacheConnectorShutdownIncomplete("ring still registered")
    )

    with pytest.raises(KvCacheConnectorShutdownIncomplete):
        executor._maybe_init_kv_connector_manager()

    assert executor._kv_connector_failed
    assert py_executor_module._failed_kv_connector_executors == {id(executor): executor}


class _StrictTwoRankComm:
    """Two-rank collective barrier that fails immediately on op-kind mismatch."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._arrived: dict[int, tuple[str, object]] = {}
        self._mismatch: str | None = None
        self._round = 0
        self._result: object = None
        self.history: list[str] = []

    def _exchange(self, rank: int, kind: str, value: object) -> object:
        with self._cond:
            my_round = self._round
            self._arrived[rank] = (kind, value)
            if len(self._arrived) == 2:
                kinds = {entry[0] for entry in self._arrived.values()}
                if len(kinds) > 1:
                    self._mismatch = f"collective mismatch: {self._arrived!r}"
                    self._cond.notify_all()
                    raise AssertionError(self._mismatch)
                self.history.append(kind)
                if kind == "allreduce":
                    self._result = max(int(entry[1]) for entry in self._arrived.values())
                else:
                    self._result = self._arrived[0][1]
                self._arrived.clear()
                self._round += 1
                self._cond.notify_all()
                return self._result
            if not self._cond.wait_for(
                lambda: self._round != my_round or self._mismatch is not None, timeout=2.0
            ):
                raise TimeoutError(f"rank {rank} timed out in {kind}")
            if self._mismatch is not None:
                raise AssertionError(self._mismatch)
            return self._result

    def allreduce(self, rank: int, value: object) -> object:
        return self._exchange(rank, "allreduce", value)

    def broadcast(self, rank: int, value: object) -> object:
        return self._exchange(rank, "broadcast", value)


@pytest.mark.parametrize(
    "windows,fail_rank",
    [
        pytest.param((64, None), 1, id="multi-group-follower-fails"),
        pytest.param((64,), 0, id="single-swa-leader-fails"),
        pytest.param((64, None), None, id="multi-group-normal-order"),
    ],
)
def test_v2_deferred_connector_syncs_layout_error_before_scheduler_broadcast(
    monkeypatch: pytest.MonkeyPatch,
    windows: tuple[int | None, ...],
    fail_rank: int | None,
) -> None:
    comm = _StrictTwoRankComm()
    rank_tls = threading.local()
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=window) for window in windows])

    monkeypatch.setattr(kv_connector_module, "mpi_rank", lambda: rank_tls.rank)
    monkeypatch.setattr(
        kv_connector_module,
        "mpi_broadcast",
        lambda obj, root=0: comm.broadcast(rank_tls.rank, obj),
    )
    monkeypatch.setattr(
        kv_cache_v2_module.Distributed,
        "get",
        staticmethod(
            lambda mapping: SimpleNamespace(
                allreduce=lambda obj, op=None: comm.allreduce(mapping.rank, obj)
            )
        ),
    )

    events: dict[int, list[str]] = {0: [], 1: []}
    errors: dict[int, BaseException | None] = {0: None, 1: None}
    executors: dict[int, PyExecutor] = {}

    def build_layout(manager: Mock) -> SimpleNamespace:
        rank = rank_tls.rank
        events[rank].append("build_layout")
        if rank == fail_rank:
            raise ValueError(f"rank {rank} layout failed")
        return layout

    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2", build_layout
    )

    def make_rank_executor(rank: int) -> PyExecutor:
        connector = _connector(capacity_only=False, enable_attention_dp=False)
        connector.defers_staging_wb_admission = True
        connector.scheduler = object() if rank == 0 else None
        connector.shutdown.return_value = True
        connector._GROUPED_SCHEDULER_METHODS = KvCacheConnectorManager._GROUPED_SCHEDULER_METHODS
        connector._run_on_leader = KvCacheConnectorManager._run_on_leader.__get__(connector)
        connector._missing_grouped_scheduler_methods = (
            KvCacheConnectorManager._missing_grouped_scheduler_methods.__get__(connector)
        )
        real_reject = KvCacheConnectorManager.reject_flat_only_scheduler.__get__(connector)
        real_warn = KvCacheConnectorManager.warn_flat_scheduler_under_swa.__get__(connector)

        def reject_spy(num_groups: int) -> None:
            events[rank].append("reject_flat")
            real_reject(num_groups)

        def warn_spy(window: int | None) -> None:
            events[rank].append("warn_swa")
            real_warn(window)

        connector.reject_flat_only_scheduler = Mock(side_effect=reject_spy)
        connector.warn_flat_scheduler_under_swa = Mock(side_effect=warn_spy)
        connector.worker.register_kv_cache_layout.side_effect = lambda _layout: events[rank].append(
            "register_layout"
        )
        executor = _connector_executor(_v2_cache(AttentionLayerConfig), connector=connector)
        executor.dist = SimpleNamespace(
            pp_size=1, cp_size=1, mapping=SimpleNamespace(world_size=2, rank=rank)
        )
        executor._kv_connector_failed = False
        executor._kv_connector_shutdown_done = False
        return executor

    def run_rank(rank: int) -> None:
        rank_tls.rank = rank
        executor = make_rank_executor(rank)
        executors[rank] = executor
        try:
            executor._maybe_init_kv_connector_manager()
        except BaseException as exc:
            errors[rank] = exc

    threads = [threading.Thread(target=run_rank, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    if fail_rank is not None:
        peer = 1 - fail_rank
        assert isinstance(errors[fail_rank], ValueError)
        assert isinstance(errors[peer], RuntimeError)
        assert "KV connector layout setup" in str(errors[peer])
        assert comm.history == ["allreduce"]
        for rank in (0, 1):
            connector = executors[rank].kv_connector_manager
            connector.reject_flat_only_scheduler.assert_not_called()
            connector.warn_flat_scheduler_under_swa.assert_not_called()
            connector.worker.register_kv_cache_layout.assert_not_called()
            connector.shutdown.assert_called_once_with()
            assert executors[rank]._kv_connector_shutdown_done is True
    else:
        assert errors == {0: None, 1: None}
        assert comm.history == ["allreduce", "broadcast"]
        for rank in (0, 1):
            assert events[rank] == ["build_layout", "reject_flat", "warn_swa", "register_layout"]
            connector = executors[rank].kv_connector_manager
            connector.wait_for_initialization.assert_called_once()
            connector.shutdown.assert_not_called()


@pytest.mark.parametrize(
    "shutdown_outcome",
    [
        pytest.param(KvCacheConnectorShutdownIncomplete("store close failed"), id="incomplete-exc"),
        pytest.param(False, id="returns-false"),
    ],
)
def test_v2_deferred_connector_unregistered_cleanup_retains_dma_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch,
    shutdown_outcome: object,
) -> None:
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=None)])
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: layout,
    )
    retained: dict[int, PyExecutor] = {}
    monkeypatch.setattr(py_executor_module, "_failed_kv_connector_executors", retained)

    connector = _connector()
    connector.defers_staging_wb_admission = True
    connector.reject_flat_only_scheduler.side_effect = NotImplementedError("flat scheduler")
    if isinstance(shutdown_outcome, BaseException):
        connector.shutdown.side_effect = shutdown_outcome
    else:
        connector.shutdown.return_value = shutdown_outcome
    executor = _connector_executor(_v2_cache(AttentionLayerConfig), connector=connector)
    executor._kv_connector_failed = False
    executor._kv_connector_shutdown_done = False

    with pytest.raises(NotImplementedError, match="flat scheduler"):
        executor._maybe_init_kv_connector_manager()

    connector.shutdown.assert_called_once_with()
    connector.worker.register_kv_cache_layout.assert_not_called()
    assert executor._kv_connector_failed is True
    assert retained == {id(executor): executor}


def test_v2_connector_skips_unregistered_cleanup_after_registration_or_for_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = SimpleNamespace(groups=[SimpleNamespace(window_size=None)])
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.build_kv_cache_layout_v2",
        lambda manager: layout,
    )

    # Once layout registration starts, the worker owns rollback; no duplicate manager shutdown.
    deferred = _connector()
    deferred.defers_staging_wb_admission = True
    deferred.worker.register_kv_cache_layout.side_effect = ValueError("wb rejected")
    deferred_exec = _connector_executor(_v2_cache(AttentionLayerConfig), connector=deferred)
    with pytest.raises(ValueError, match="wb rejected"):
        deferred_exec._maybe_init_kv_connector_manager()
    deferred.shutdown.assert_not_called()

    # Legacy connectors keep their existing pre-registration error path unchanged.
    legacy = _connector()
    legacy.reject_flat_only_scheduler.side_effect = NotImplementedError("flat scheduler")
    legacy_exec = _connector_executor(_v2_cache(AttentionLayerConfig), connector=legacy)
    with pytest.raises(NotImplementedError, match="flat scheduler"):
        legacy_exec._maybe_init_kv_connector_manager()
    legacy.shutdown.assert_not_called()
