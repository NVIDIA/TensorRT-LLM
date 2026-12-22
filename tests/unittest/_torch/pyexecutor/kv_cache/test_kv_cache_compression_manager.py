# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the KV-cache compression manager lifecycle and factory."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest
from test_common.interface_checks import verify_instance

from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager,
    KVCacheCompressionManager,
    ResourceManager,
    ResourceManagerType,
)
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    ColdPageQuantizationCompressionConfig,
    KvCacheCompressionConfig,
    TriAttentionKvCacheCompressionConfig,
)
from tensorrt_llm.quantization import QuantAlgo

pytestmark = pytest.mark.cpu_only

# ---------------------------------------------------------------------- #
# Mock infra: in-memory managers / requests (avoid touching V2 / model).  #
# ---------------------------------------------------------------------- #


class _RecordingMixin:
    """Mixin that records every hook invocation, to assert the RM-API -> hook
    translation without real algorithm side-effects."""

    def __init__(self, kv_cache_manager, record_list, name="m"):
        # pyrefly: ignore [bad-argument-count]
        super().__init__(_compression_config())
        assert isinstance(self, KVCacheCompressionManager)
        self.bind_kv_cache_managers(kv_cache_manager)
        self._record_list = record_list
        self._name = name

    def _record(self, hook_name: str):
        self._record_list.append(f"{self._name}:{hook_name}")


class _MockCompressionManager(_RecordingMixin, KVCacheCompressionManager):
    """Mock manager that records iteration lifecycle hooks."""

    def on_request_init(self, request):
        self._record("on_request_init")

    def on_context_step_end(self, requests):
        self._record(f"on_context_step_end[{len(requests)}]")

    def on_generation_step_end(self, scheduled_batch):
        self._record("on_generation_step_end")

    def on_request_finish(self, request):
        self._record("on_request_finish")


class _PhysicalLengthChangingConfig(KvCacheCompressionConfig):
    changes_physical_kv_length: ClassVar[bool] = True


class _BlockReuseCompatibleConfig(KvCacheCompressionConfig):
    def supports_block_reuse(self) -> bool:
        return True


def _compression_config() -> KvCacheCompressionConfig:
    return KvCacheCompressionConfig(algorithm="test")


def _factory_model_engine(
    *,
    pretrained_config: object | None = None,
    quant_config: object | None = None,
    spec_config: object | None = None,
    helix: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: helix),
        cuda_graph_batch_sizes=[],
        cuda_graph_padding_enabled=False,
        spec_config=spec_config,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=pretrained_config,
                quant_config=quant_config,
            )
        ),
    )


def _v2_manager(*, is_draft: bool):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    manager = KVCacheManagerV2.__new__(KVCacheManagerV2)
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    manager.kv_cache_type = CacheType.SELF
    manager.enable_block_reuse = False
    manager.kv_compression_manages_history = False
    manager.is_draft = is_draft
    return manager


@pytest.fixture
def fake_kv_cache_manager():
    """A stand-in KVCacheManagerV2 for compression-manager unit tests."""
    return _v2_manager(is_draft=False)


def _req(rid, first_chunk=True):
    r = MagicMock(name=f"req{rid}")
    r.py_request_id = rid
    r.py_request_resources_released = False
    r.is_first_context_chunk = first_chunk
    return r


def _batch(context=(), generation=(), last_chunk=()):
    b = MagicMock(name="ScheduledRequests")
    b.context_requests = list(context)
    b.generation_requests = list(generation)
    b.context_requests_last_chunk = list(last_chunk)
    return b


# ---------------------------------------------------------------------- #
# 1. KVCacheCompressionManager contract                                   #
# ---------------------------------------------------------------------- #


class TestBaseABC:
    def test_inherits_base_resource_manager(self):
        # So PyExecutor's main loop auto-invokes prepare/update/free_resources.
        assert issubclass(KVCacheCompressionManager, BaseResourceManager)

    def test_retains_optional_pretrained_config(self):
        pretrained_config = object()
        manager = KVCacheCompressionManager(
            _compression_config(), pretrained_config=pretrained_config
        )

        assert manager.pretrained_config is pretrained_config

    def test_lifecycle_hooks_default_noop(self, fake_kv_cache_manager):
        m = KVCacheCompressionManager(_compression_config())
        m.bind_kv_cache_managers(fake_kv_cache_manager)
        assert m.on_request_init(MagicMock()) is None
        assert m.on_context_chunk_end is None
        assert m.on_context_step_end([MagicMock()]) is None
        assert m.on_generation_step_begin(MagicMock()) is None
        assert m.on_generation_step_end(MagicMock()) is None
        assert m.on_request_finish(MagicMock()) is None

    def test_hooks_accept_extra_kwargs(self, fake_kv_cache_manager):
        # **kwargs lets the framework pass new args later without breaking
        # existing overrides.
        m = KVCacheCompressionManager(_compression_config())
        m.bind_kv_cache_managers(fake_kv_cache_manager)
        assert m.on_request_init(MagicMock(), future_arg=1) is None
        assert m.on_generation_step_end(MagicMock(), future_arg=1) is None

    def test_resource_counts_are_zero(self, fake_kv_cache_manager):
        m = KVCacheCompressionManager(_compression_config())
        m.bind_kv_cache_managers(fake_kv_cache_manager)
        # The manager owns no physical resources (the V2 cache manager does),
        # so it must not gate the scheduler.
        assert m.get_max_resource_count() == 0
        assert m.get_needed_resource_to_completion(MagicMock()) == 0

    def test_physical_length_change_marks_target_and_draft_v2(self):
        # The draft cache is compacted together with the target, so both
        # managers diverge from the logical length in the same way.
        target = _v2_manager(is_draft=False)
        draft = _v2_manager(is_draft=True)

        config = _PhysicalLengthChangingConfig(algorithm="test")
        manager = KVCacheCompressionManager(config)
        manager.bind_kv_cache_managers(target, draft)

        assert manager.kv_cache_manager is target
        assert manager.draft_kv_cache_manager is draft
        assert manager.has_independent_draft_kv_cache
        assert target.kv_compression_manages_history is True
        assert draft.kv_compression_manages_history is True

    def test_rejects_non_v2_ownership(self):
        config = _compression_config()
        with pytest.raises(TypeError, match="requires KVCacheManagerV2"):
            KVCacheCompressionManager(config).bind_kv_cache_managers(MagicMock())
        with pytest.raises(TypeError, match="requires KVCacheManagerV2"):
            KVCacheCompressionManager(config).bind_kv_cache_managers(
                _v2_manager(is_draft=False), MagicMock()
            )

    def test_request_field_defaults_to_zero(self):
        """LlmRequest carries the compression count (the manager's only
        channel to the runtime); a fresh request must default to 0 so runs
        without a compression manager are unchanged."""
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
        from tensorrt_llm.bindings import SamplingConfig

        request = LlmRequest(
            request_id=1,
            max_new_tokens=8,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        assert request.py_num_compressed_tokens == 0


# ---------------------------------------------------------------------- #
# 2. Resource-manager API -> lifecycle-hook translation                   #
# ---------------------------------------------------------------------- #


class TestResourceManagerAPI:
    @pytest.mark.parametrize("skip_target", [False, True])
    def test_update_preserves_other_managers_and_metadata(self, skip_target: bool) -> None:
        calls = []
        metadata = MagicMock(name="attention_metadata")
        draft = MagicMock(name="draft_kv_cache_manager")
        target = MagicMock(name="target_kv_cache_manager")
        compression = MagicMock(name="compression_manager")
        draft.update_resources.side_effect = lambda *args: calls.append(("draft", args))
        target.update_resources.side_effect = lambda *args: calls.append(("target", args))
        compression.update_resources.side_effect = lambda *args: calls.append(("compression", args))
        manager = ResourceManager(
            {
                ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft,
                ResourceManagerType.KV_CACHE_MANAGER: target,
                ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: compression,
            }
        )
        batch = _batch(generation=[_req(1)])

        manager.update_resources(batch, metadata, 2.0, skip_kv_cache_manager=skip_target)

        expected = [("draft", (batch,))]
        if not skip_target:
            expected.append(("target", (batch, metadata, 2.0)))
        expected.append(("compression", (batch,)))
        assert calls == expected

    def test_real_v2_target_receives_relocation_metadata(self):
        from tensorrt_llm._torch.pyexecutor.kv_cache import (
            kv_cache_manager_v2 as kv_cache_v2_module,
        )

        target = _v2_manager(is_draft=False)
        target.kv_cache_map = {}
        batch = _batch(generation=[_req(1)])
        metadata = MagicMock(name="attention_metadata")
        manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: target})

        with patch.object(kv_cache_v2_module, "_update_kv_cache_draft_token_location") as relocate:
            manager.update_resources(batch, metadata, 2.0)

        relocate.assert_called_once_with(
            target, batch, metadata, 2.0, include_finished_requests=True
        )

    def test_prepare_fires_init_on_first_chunk_only(self, fake_kv_cache_manager):
        rec = []
        m = _MockCompressionManager(fake_kv_cache_manager, rec, "s")
        # First prefill chunk -> init fires.
        m.prepare_resources(_batch(context=[_req(1, first_chunk=True)]))
        # A later (non-first) chunk of the same request -> no re-init.
        m.prepare_resources(_batch(context=[_req(1, first_chunk=False)]))
        assert rec == ["s:on_request_init"]

    def test_update_fires_context_end_on_last_chunk(self, fake_kv_cache_manager):
        rec = []
        m = _MockCompressionManager(fake_kv_cache_manager, rec, "s")
        req = _req(1)
        # Final prefill chunks this iteration -> one batched context_step_end.
        req2 = _req(2)
        batch = _batch(context=[req, req2], last_chunk=[req, req2])
        m.prepare_resources(batch)
        m.update_resources(batch)
        assert "s:on_context_step_end[2]" in rec
        assert rec[-1] == "s:on_generation_step_end"
        # Subsequent decode iteration (not in last_chunk) -> no context_step_end.
        rec.clear()
        m.update_resources(_batch(generation=[req]))
        assert rec == ["s:on_generation_step_end"]

    def test_retry_observes_only_the_executed_chunk(self, fake_kv_cache_manager):
        class Observer(_MockCompressionManager):
            def on_context_chunk_end(self, requests):
                self._record("observed")

        events = []
        manager = Observer(fake_kv_cache_manager, events)
        request = _req(7, first_chunk=False)
        manager.prepare_resources(_batch(context=[request]))  # Veto before forward.
        retry = _batch(context=[request], last_chunk=[request])
        manager.prepare_resources(retry)
        manager.on_context_chunk_end(retry.context_requests)
        manager.update_resources(retry)
        assert events == ["m:observed", "m:on_context_step_end[1]", "m:on_generation_step_end"]

    @pytest.mark.parametrize("observes_chunks", [True, False])
    def test_final_context_excludes_released_and_recomputing_requests(
        self, fake_kv_cache_manager, observes_chunks
    ):
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

        manager = _MockCompressionManager(fake_kv_cache_manager, [])
        manager.on_context_step_end = MagicMock()
        rows = [_req(i) for i in range(5)]
        done, replay, encoder, restarted, live = rows
        batch = _batch(context=rows, last_chunk=rows)
        manager.prepare_resources(batch)
        if observes_chunks:
            manager.on_context_chunk_end = MagicMock()
            manager.on_context_chunk_end(rows)
        for req in (done, replay, encoder, restarted):
            manager.free_resources(req)
        done.py_request_resources_released = True
        replay.state = LlmRequestState.CONTEXT_INIT
        encoder.state = LlmRequestState.ENCODER_INIT
        # Replay can also advance before the previous batch's late update.
        retry = _batch(context=[restarted], last_chunk=[restarted])
        manager.prepare_resources(retry)
        restarted.state = LlmRequestState.GENERATION_IN_PROGRESS
        manager.update_resources(batch)
        manager.on_context_step_end.assert_called_once_with([live])
        manager.update_resources(retry)
        manager.on_context_step_end.assert_called_with([restarted])

    def test_no_final_hook_skips_completed_rows(self):
        manager = KVCacheCompressionManager(_compression_config())
        manager.on_generation_step_end = MagicMock()
        batch = _batch()
        completed = MagicMock()
        completed.__iter__.side_effect = AssertionError("unexpected final prefill scan")
        batch.context_requests_last_chunk = completed
        manager.prepare_resources(batch)
        manager.update_resources(batch)
        manager.on_generation_step_end.assert_called_once_with(batch)

    def test_step_end_fires_once_per_iteration(self, fake_kv_cache_manager):
        rec = []
        m = _MockCompressionManager(fake_kv_cache_manager, rec, "s")
        m.update_resources(_batch(generation=[_req(1), _req(2)]))
        assert rec.count("s:on_generation_step_end") == 1

    def test_free_fires_finish(self, fake_kv_cache_manager):
        rec = []
        m = _MockCompressionManager(fake_kv_cache_manager, rec, "s")
        m.free_resources(_req(1))
        assert rec == ["s:on_request_finish"]


# ---------------------------------------------------------------------- #
# 3. Factory                                                              #
# ---------------------------------------------------------------------- #


class TestFactory:
    def test_returns_none_when_no_algorithm_registered(self) -> None:
        cfg = MagicMock()
        cfg.algorithm = "made_up_method"
        assert (
            create_kv_cache_compression_manager(
                cfg,
                model_engine=_factory_model_engine(),
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )
            is None
        )

    def test_warns_for_unregistered_algorithm(self) -> None:
        cfg = MagicMock()
        cfg.algorithm = "made_up_method"
        with patch.object(util_mod, "logger") as mock_logger:
            create_kv_cache_compression_manager(
                cfg,
                model_engine=_factory_model_engine(),
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )
            mock_logger.warning.assert_called_once()

    def test_triattention_requires_sm100_family(self):
        cfg = MagicMock()
        cfg.algorithm = "triattention"
        with (
            patch.object(util_mod, "is_sm_100f", return_value=False),
            pytest.raises(ValueError, match="SM100-family"),
        ):
            util_mod.validate_kv_cache_compression_compatibility(
                cfg,
                SimpleNamespace(enable_block_reuse=False),
                None,
            )

    def test_capabilities_default_false(self):
        config = KvCacheCompressionConfig(algorithm="offload")
        target = _v2_manager(is_draft=False)
        assert config.changes_physical_kv_length is False
        assert config.supports_block_reuse() is False
        assert config.supports_speculative_decoding() is False
        m = KVCacheCompressionManager(config)
        m.bind_kv_cache_managers(target)
        assert target.kv_compression_manages_history is False
        assert not hasattr(m, "spec_config")

    def test_spec_gate_uses_config_capability(self):
        from tensorrt_llm._torch.pyexecutor._util import validate_kv_cache_compression_compatibility
        from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

        config = KvCacheCompressionConfig(algorithm="offload")
        kv_cache_config = SimpleNamespace(enable_block_reuse=False)
        spec_config = SimpleNamespace(spec_dec_mode=SpeculativeDecodingMode.DFLASH)
        with pytest.raises(ValueError, match="speculative decoding"):
            validate_kv_cache_compression_compatibility(
                config,
                kv_cache_config,
                spec_config,
            )
        validate_kv_cache_compression_compatibility(
            config,
            kv_cache_config,
            None,
        )


def _new_cache_creator() -> util_mod.KvCacheCreator:
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._cache_transceiver_config = None
    creator._llm_args = SimpleNamespace(extra_resource_managers={})
    return verify_instance(
        creator,
        "tensorrt_llm._torch.pyexecutor._util:KvCacheCreator",
        members=("_cache_transceiver_config", "_get_draft_cache_cost"),
    )


class TestKvCacheCreatorLifecycle:
    def test_estimation_still_creates_triattention_manager(self) -> None:
        config = SimpleNamespace(algorithm="triattention")
        pretrained_config = object()
        expected_manager = MagicMock(
            provides_cold_page_codec=False,
            uses_iteration_lifecycle=True,
        )
        creator = _new_cache_creator()
        creator._is_kv_cache_manager_v2 = True
        creator._skip_est = False
        creator._max_seq_len = 1024
        creator._kv_cache_config = SimpleNamespace(
            host_cache_size=None, disk_cache_size=None, remote_cache_config=None
        )
        creator._llm_args = SimpleNamespace(kv_cache_compression_config=config)
        creator._model_engine = _factory_model_engine(pretrained_config=pretrained_config)
        creator._is_encoder_decoder = MagicMock(return_value=False)
        creator._is_disagg = False
        creator._should_create_separate_draft_kv_cache = MagicMock(return_value=False)
        target_manager = object()
        creator._create_kv_cache_manager = MagicMock(return_value=target_manager)

        with patch.object(
            util_mod,
            "create_kv_cache_compression_manager",
            return_value=expected_manager,
        ) as factory:
            resources = {}
            creator.build_managers(resources, estimating_kv_cache=True)

        factory.assert_called_once_with(
            config,
            model_engine=creator._model_engine,
            kv_cache_config=creator._kv_cache_config,
            is_disagg=False,
            has_independent_draft_kv_cache=False,
        )
        assert resources[ResourceManagerType.KV_CACHE_MANAGER] is target_manager
        assert resources[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER] is expected_manager
        expected_manager.bind_kv_cache_managers.assert_not_called()

    def test_teardown_pops_and_shuts_down_compression_manager(self) -> None:
        creator = _new_cache_creator()
        compression_manager = MagicMock()
        resources = {
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: compression_manager,
            ResourceManagerType.KV_CACHE_MANAGER: MagicMock(),
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER: None,
        }

        creator.teardown_managers(resources)

        compression_manager.shutdown.assert_called_once_with()
        assert ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER not in resources


def test_profile_teardown_preserves_injected_observer(fake_kv_cache_manager):
    from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager

    observer = KVCacheCompressionManager(_compression_config())
    observer.shutdown = MagicMock(wraps=observer.shutdown)
    observer.on_context_chunk_end = MagicMock()
    creator = _new_cache_creator()
    key = ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
    creator._llm_args.extra_resource_managers[key] = observer
    bind_compression_manager(observer, SimpleNamespace(world_size=1), fake_kv_cache_manager, None)
    creator.teardown_managers({key: observer})
    assert observer.kv_cache_manager is None
    observer.shutdown.assert_not_called()

    serving = _v2_manager(is_draft=False)
    bind_compression_manager(observer, SimpleNamespace(world_size=1), serving, None)
    assert observer.kv_cache_manager is serving
    observer.on_context_chunk_end([_req(1)])
    observer.on_context_chunk_end.assert_called_once()
    observer.shutdown()
    observer.shutdown.assert_called_once()


@pytest.mark.parametrize("failure", ["detach", "between_phases", "serving_bind", "warmup"])
def test_observer_cleanup_on_startup_failure(failure):
    from tensorrt_llm._torch.kv_cache_compression import runtime

    class Observer(KVCacheCompressionManager):
        # This observer owns only its scratch, never the target cache.
        scratch = None

        def bind_kv_cache_managers(self, target, draft=None):
            assert self.scratch is None
            self.scratch = bytearray(16)
            if target is serving and failure == "serving_bind":
                raise RuntimeError(failure)

        def unbind_kv_cache_managers(self):
            if failure == "detach":
                raise RuntimeError(failure)
            self.scratch = None

        def shutdown(self):
            events.append("shutdown")
            self.scratch = None

    observer = Observer(_compression_config())
    serving, mapping = object(), SimpleNamespace(world_size=1)
    args = SimpleNamespace(
        extra_resource_managers={ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: observer}
    )
    events = []
    with (
        patch.object(runtime.torch.cuda, "is_available", return_value=True),
        patch.object(runtime.torch.cuda, "synchronize", side_effect=lambda: events.append("drain")),
        pytest.raises(RuntimeError, match=failure),
        runtime.compression_startup(observer),
    ):
        runtime.bind_compression_manager(observer, mapping, object(), None)
        runtime.release_compression_manager(observer, profiling_args=args)
        assert observer.scratch is None
        if failure == "between_phases":
            raise RuntimeError(failure)
        runtime.bind_compression_manager(observer, mapping, serving, None)
        assert failure == "warmup"
        raise RuntimeError(failure)

    runtime.release_compression_manager(observer)
    assert observer.scratch is None
    assert events[-2:] == ["drain", "shutdown"]
    assert events.count("shutdown") == 1


def test_kvcc_connector_admission():
    from tensorrt_llm._torch.kv_cache_compression.runtime import validate_connector
    from tensorrt_llm._torch.kv_cache_compression.triattention.triattention import (
        TriAttentionCompressionManager,
    )
    from tensorrt_llm._torch.pyexecutor.connectors.registry import CONNECTOR_REGISTRY

    class MovingWorker:
        capacity_only = True

        def __init__(self):
            self.capacity_only = False

    class CapacityWorker:
        @property
        def capacity_only(self):
            return True

    args = SimpleNamespace(
        kv_cache_compression_config=_PhysicalLengthChangingConfig(algorithm="triattention"),
        extra_resource_managers={},
        kv_connector_config=SimpleNamespace(connector_module="custom", context_only=False),
    )
    with pytest.raises(NotImplementedError, match="published"):
        validate_connector(args, MovingWorker(), False)
    validate_connector(args, MovingWorker(), True)
    validate_connector(args, CapacityWorker(), False)

    class CustomPolicy(TriAttentionCompressionManager):
        pass

    key = ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
    config = args.kv_cache_compression_config
    args.kv_cache_compression_config = None
    for cls in (TriAttentionCompressionManager, CustomPolicy):
        policy = cls.__new__(cls)
        policy.config = config
        args.extra_resource_managers[key] = policy
        with (
            nullcontext()
            if cls is TriAttentionCompressionManager
            else pytest.raises(NotImplementedError)
        ):
            validate_connector(args, MovingWorker(), True)
        with pytest.raises(NotImplementedError):
            validate_connector(args, MovingWorker(), False)
    args.extra_resource_managers.clear()
    args.kv_cache_compression_config = config
    args.kv_connector_config.connector_module = CONNECTOR_REGISTRY["mooncake-store"][
        "connector_module"
    ]
    with pytest.raises(NotImplementedError, match="mooncake"):
        validate_connector(args, CapacityWorker(), False)
    args.kv_cache_compression_config = SimpleNamespace(algorithm="quantization_for_cold_page")
    args.extra_resource_managers[key] = KVCacheCompressionManager(_compression_config())
    validate_connector(args, MovingWorker(), False)
    args.extra_resource_managers[key] = KVCacheCompressionManager(config)
    with pytest.raises(ValueError, match="length-preserving"):
        validate_connector(args, MovingWorker(), False)


def test_binding_preserves_observer_identity_and_votes_on_all_stages(fake_kv_cache_manager):
    from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager

    class Observer(KVCacheCompressionManager):
        __slots__ = ("pool",)

        def bind_kv_cache_managers(self, target, draft=None):
            super().bind_kv_cache_managers(target, draft)
            self.pool = target
            if rank >= 2:  # Only the last pipeline stage observes chunks.
                self.on_context_chunk_end = self.observe

        def observe(self, requests):
            assert self is manager and self.pool is fake_kv_cache_manager

    with patch.object(util_mod.Distributed, "get") as dist:
        dist.return_value.allreduce.return_value = 0
        for rank in range(4):
            manager = Observer(_compression_config())
            bind_compression_manager(
                manager, SimpleNamespace(world_size=4), fake_kv_cache_manager, None
            )
            assert manager.pool is fake_kv_cache_manager
            if rank >= 2:
                assert manager.on_context_chunk_end is not None
                manager.on_context_chunk_end([])
            assert dist.return_value.allreduce.call_count == rank + 1


@pytest.mark.parametrize("failure", [None, "local", "peer"])
def test_binding_vote_precedes_history_ownership(fake_kv_cache_manager, failure):
    from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager

    manager = KVCacheCompressionManager(_PhysicalLengthChangingConfig(algorithm="test"))

    def vote(failed, **kw):
        assert kw["op"] == ReduceOp.MAX
        assert failed == int(failure == "local")
        assert not fake_kv_cache_manager.kv_compression_manages_history
        return int(failure is not None)

    draft = object() if failure == "local" else None
    expected = {"local": TypeError, "peer": RuntimeError}
    mapping = SimpleNamespace(world_size=2)
    with patch.object(util_mod.Distributed, "get") as dist:
        dist.return_value.allreduce.side_effect = vote
        with pytest.raises(expected[failure]) if failure else nullcontext():
            bind_compression_manager(manager, mapping, fake_kv_cache_manager, draft)
        dist.return_value.allreduce.assert_called_once()
        assert fake_kv_cache_manager.kv_compression_manages_history == (failure is None)
        assert manager.kv_cache_manager is (fake_kv_cache_manager if failure is None else None)
        assert manager._binding_state == ("detached" if failure else "bound")


def test_executor_binds_iteration_manager_after_extra_resource_registration() -> None:
    class _StopAfterBind(Exception):
        pass

    target_manager = object()
    draft_manager = object()
    compression_manager = MagicMock()
    resources = {
        ResourceManagerType.KV_CACHE_MANAGER: target_manager,
        ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft_manager,
    }
    llm_args = SimpleNamespace(
        enable_low_latency_host_dispatch=False,
        extra_resource_managers={
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: compression_manager,
        },
    )
    model_engine = SimpleNamespace(spec_config=None)

    with (
        patch.object(util_mod, "set_low_latency_dispatch"),
        patch.object(util_mod, "ResourceManager", side_effect=_StopAfterBind),
        pytest.raises(_StopAfterBind),
    ):
        util_mod.create_py_executor_instance(
            dist=None,
            resources=resources,
            mapping=SimpleNamespace(world_size=1),
            llm_args=llm_args,
            ctx_chunk_config=None,
            model_engine=model_engine,
            start_worker=False,
            sampler=None,
            drafter=None,
            max_num_sequences=1,
        )

    compression_manager.bind_kv_cache_managers.assert_called_once_with(
        target_manager, draft_manager
    )


@pytest.mark.parametrize(
    "provides_cold_page_codec",
    (True, False),
    ids=("cold-codec", "iteration-manager"),
)
def test_build_routes_compression_manager_by_capabilities(
    provides_cold_page_codec: bool,
) -> None:
    creator = _new_cache_creator()
    creator._skip_est = False
    creator._max_seq_len = 1024
    creator._kv_cache_config = SimpleNamespace(enable_block_reuse=False)
    compression_config = SimpleNamespace(algorithm="triattention")
    pretrained_config = object()
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=compression_config)
    creator._model_engine = _factory_model_engine(pretrained_config=pretrained_config)
    creator._kv_connector_manager = None
    creator._is_disagg = False
    creator._is_kv_cache_manager_v2 = True
    creator._fp8_ctx_mla_kv_len_cap = None
    creator._is_encoder_decoder = MagicMock(return_value=False)
    creator._should_create_separate_draft_kv_cache = MagicMock(return_value=True)
    creator._needs_gpu_kv_cache_budget_split = MagicMock(return_value=False)

    build_order = []
    compression_manager = SimpleNamespace(
        provides_cold_page_codec=provides_cold_page_codec,
        uses_iteration_lifecycle=not provides_cold_page_codec,
        bind_kv_cache_managers=MagicMock(side_effect=lambda *_args: build_order.append("bind")),
    )
    target_config = object()
    draft_config = object()
    target_manager = SimpleNamespace()
    draft_manager = object()
    creator._split_kv_cache_budget_for_draft = MagicMock(
        side_effect=[(target_config, draft_config), (target_config, draft_config)]
    )
    creator._create_kv_cache_manager = MagicMock(
        side_effect=lambda *_args, **_kwargs: build_order.append("target") or target_manager
    )
    creator._create_one_model_draft_kv_cache_manager = MagicMock(
        side_effect=lambda *_args, **_kwargs: build_order.append("draft") or draft_manager
    )

    resources = {}
    with patch.object(
        util_mod,
        "create_kv_cache_compression_manager",
        side_effect=lambda *_args, **_kwargs: build_order.append("factory") or compression_manager,
    ) as factory:
        creator.build_managers(resources)

    expected_codec_provider = compression_manager if provides_cold_page_codec else None
    factory.assert_called_once_with(
        compression_config,
        model_engine=creator._model_engine,
        kv_cache_config=target_config,
        is_disagg=False,
        has_independent_draft_kv_cache=True,
    )
    assert (
        creator._create_kv_cache_manager.call_args.kwargs["cold_page_codec_provider"]
        is expected_codec_provider
    )
    assert (
        creator._create_one_model_draft_kv_cache_manager.call_args.kwargs[
            "cold_page_codec_provider"
        ]
        is expected_codec_provider
    )
    assert resources[ResourceManagerType.KV_CACHE_MANAGER] is target_manager
    assert resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] is draft_manager
    if provides_cold_page_codec:
        assert ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER not in resources
        compression_manager.bind_kv_cache_managers.assert_not_called()
        assert build_order == ["factory", "target", "draft"]
    else:
        assert resources[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER] is compression_manager
        compression_manager.bind_kv_cache_managers.assert_not_called()
        assert build_order == ["factory", "target", "draft"]


# ---------------------------------------------------------------------- #
# 4. Canonical names live in resource_manager, not in the sparse module   #
# ---------------------------------------------------------------------- #


class TestCanonicalImports:
    def test_names_importable_from_canonical_modules(self):
        from tensorrt_llm._torch.pyexecutor import _util, resource_manager

        # Base class stays in resource_manager (it IS a resource manager); the
        # factory lives in _util next to _create_kv_cache_manager.
        assert hasattr(resource_manager, "KVCacheCompressionManager")
        assert hasattr(_util, "create_kv_cache_compression_manager")

    def test_names_not_in_sparse_module(self):
        # The framework moved out of attention/backends/sparse/ (it is not a
        # sparse-attention backend); the sparse package no longer exports it.
        from tensorrt_llm._torch.attention.backends import sparse

        assert not hasattr(sparse, "KVCacheCompressionManager")
        assert not hasattr(sparse, "create_kv_cache_compression_manager")


# ---------------------------------------------------------------------- #
# 5. Compression compatibility gate                                      #
# ---------------------------------------------------------------------- #


class TestCompressionCompatibility:
    @pytest.mark.parametrize(
        "config",
        (
            ColdPageQuantizationCompressionConfig(),
            TriAttentionKvCacheCompressionConfig(calibration_path="triattention-calibration.pt"),
        ),
    )
    def test_helix_is_rejected(
        self,
        config: KvCacheCompressionConfig,
    ) -> None:
        model_engine = SimpleNamespace(
            mapping=SimpleNamespace(has_cp_helix=lambda: True),
            spec_config=None,
            model=SimpleNamespace(model_config=SimpleNamespace(quant_config=None)),
        )
        with pytest.raises(ValueError, match="HELIX"):
            create_kv_cache_compression_manager(
                config,
                model_engine=model_engine,
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )

    def test_helix_is_rejected_before_redundant_cold_quantization(self) -> None:
        model_engine = SimpleNamespace(
            mapping=SimpleNamespace(has_cp_helix=lambda: True),
            spec_config=None,
            model=SimpleNamespace(
                model_config=SimpleNamespace(
                    quant_config=SimpleNamespace(kv_cache_quant_algo=QuantAlgo.NVFP4)
                )
            ),
        )
        with pytest.raises(ValueError, match="HELIX"):
            create_kv_cache_compression_manager(
                ColdPageQuantizationCompressionConfig(),
                model_engine=model_engine,
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )

    def test_raises_when_reuse_on(self):
        config = _compression_config()
        with pytest.raises(ValueError, match="block reuse"):
            util_mod.validate_kv_cache_compression_compatibility(
                config,
                SimpleNamespace(enable_block_reuse=True),
                None,
            )

    def test_ok_when_reuse_off(self):
        util_mod.validate_kv_cache_compression_compatibility(
            _compression_config(),
            SimpleNamespace(enable_block_reuse=False),
            None,
        )

    def test_block_reuse_capability_allows_reuse(self):
        config = _BlockReuseCompatibleConfig(algorithm="test")
        util_mod.validate_kv_cache_compression_compatibility(
            config,
            SimpleNamespace(enable_block_reuse=True),
            None,
        )


class TestColdPageCodecIdentity:
    """The name a store outside the cache keys encoded pages by."""

    @staticmethod
    def _provider(model_type: str = "qwen3_5", **fields):
        from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page.nvfp4_quantization import (
            Nvfp4ColdPageQuantizationCompression,
        )

        return Nvfp4ColdPageQuantizationCompression(
            ColdPageQuantizationCompressionConfig(**fields),
            pretrained_config=SimpleNamespace(model_type=model_type),
        )

    @classmethod
    def _identity(cls, **fields) -> str:
        return cls._provider(**fields).cold_page_encoding_fingerprint()

    def test_equal_settings_give_equal_identities(self):
        assert self._identity() == self._identity()
        assert self._identity().startswith("quantization_for_cold_page-")

    @pytest.mark.parametrize(
        "model_type, fields",
        [
            ("qwen3_5", {"skip_rope_quantization": True}),
            ("deepseek_v4", {"nvfp4_residual_dim": 0}),
            ("qwen3_5", {"mixed_precision_last_n": 64}),
        ],
    )
    def test_any_setting_that_changes_the_encoding_changes_the_identity(self, model_type, fields):
        assert self._identity(model_type=model_type, **fields) != self._identity(
            model_type=model_type
        )

    def test_settings_the_model_ignores_leave_the_identity(self):
        """Dropped for models they do not apply to, so servers writing the same bytes share pages."""
        assert self._identity(model_type="llama", skip_rope_quantization=True) == self._identity(
            model_type="llama"
        )
        # The residual dimension shapes only the DeepSeek-V4 layout.
        assert self._identity(nvfp4_residual_dim=0) == self._identity()

    def test_scales_count_by_value_not_by_where_they_came_from(self, monkeypatch):
        from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page import (
            nvfp4_quantization,
        )

        monkeypatch.setattr(nvfp4_quantization, "_load_modelopt_nvfp4_scales", lambda _path: {})
        uncalibrated = self._identity()
        # A checkpoint that yields no scales encodes like none at all.
        assert self._identity(scale_checkpoint_path="/ckpt/a") == uncalibrated

        provider = self._provider(scale_checkpoint_path="/ckpt/a")
        provider._model_scales = {0: {"k": (0.5, 2.0)}}
        calibrated = provider.cold_page_encoding_fingerprint()
        assert calibrated != uncalibrated
        provider._model_scales = {0: {"k": (0.25, 4.0)}}
        assert provider.cold_page_encoding_fingerprint() != calibrated

    def test_the_encoded_format_version_is_part_of_the_identity(self, monkeypatch):
        from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page.nvfp4_quantization import (
            Nvfp4ColdPageQuantizationCompression,
        )

        before = self._identity()
        monkeypatch.setattr(
            Nvfp4ColdPageQuantizationCompression,
            "cold_page_format_version",
            Nvfp4ColdPageQuantizationCompression.cold_page_format_version + 1,
        )
        assert self._identity() != before

    def test_a_codec_without_a_format_version_cannot_be_named(self):
        """A later release changing the format would otherwise reuse the name."""
        manager = SimpleNamespace(
            config=ColdPageQuantizationCompressionConfig(), cold_page_format_version=None
        )
        manager.cold_page_fingerprint_settings = lambda: {}
        with pytest.raises(NotImplementedError, match="cold_page_format_version"):
            KVCacheCompressionManager.cold_page_encoding_fingerprint(manager)

    def test_the_default_covers_every_config_field(self):
        """A method that derives nothing at runtime is named by its config alone."""

        def identity(config) -> str:
            manager = SimpleNamespace(config=config, cold_page_format_version=1)
            manager.cold_page_fingerprint_settings = (
                lambda: KVCacheCompressionManager.cold_page_fingerprint_settings(manager)
            )
            return KVCacheCompressionManager.cold_page_encoding_fingerprint(manager)

        default = ColdPageQuantizationCompressionConfig()
        assert identity(default) == identity(ColdPageQuantizationCompressionConfig())
        assert identity(default) != identity(
            ColdPageQuantizationCompressionConfig(mixed_precision_first_n=4)
        )

    @staticmethod
    def _turboquant_identity(model_type: str = "qwen3_5", **fields) -> str:
        from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page.turboquant_quantization import (
            TurboQuantColdPageQuantizationCompression,
        )

        return TurboQuantColdPageQuantizationCompression(
            ColdPageQuantizationCompressionConfig(quant="turboquant", **fields),
            pretrained_config=SimpleNamespace(model_type=model_type),
        ).cold_page_encoding_fingerprint()

    def test_turboquant_pages_are_named_apart_from_nvfp4_pages(self):
        turboquant = self._turboquant_identity()
        assert turboquant.startswith("quantization_for_cold_page-")
        assert turboquant == self._turboquant_identity()
        assert turboquant != self._identity()

    @pytest.mark.parametrize(
        "model_type, fields",
        [
            ("qwen3_5", {"turboquant_bits": 3}),
            ("qwen3_5", {"turboquant_seed": 1}),
            ("qwen3_5", {"skip_rope_quantization": True}),
            ("qwen3_5", {"mixed_precision_last_n": 64}),
        ],
    )
    def test_any_turboquant_setting_that_changes_the_encoding_changes_the_identity(
        self, model_type, fields
    ):
        assert self._turboquant_identity(model_type, **fields) != self._turboquant_identity(
            model_type
        )

    def test_turboquant_settings_the_model_ignores_leave_the_identity(self):
        assert self._turboquant_identity(
            "llama", skip_rope_quantization=True
        ) == self._turboquant_identity("llama")

    def test_a_codec_that_cannot_name_its_pages_leaves_them_unencoded(self):
        """The manager reports no identity, so a store outside the cache keeps raw pages."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        def identity(provider):
            manager = SimpleNamespace(
                _cold_page_codec_provider=provider, is_estimating_kv_cache=False
            )
            return KVCacheManagerV2.cold_page_encoding_fingerprint.fget(manager)

        unversioned = SimpleNamespace(
            config=ColdPageQuantizationCompressionConfig(), cold_page_format_version=None
        )
        unversioned.cold_page_fingerprint_settings = lambda: {}
        unversioned.cold_page_encoding_fingerprint = (
            lambda: KVCacheCompressionManager.cold_page_encoding_fingerprint(unversioned)
        )
        assert identity(unversioned) is None
        # A provider outside the compression framework, with no naming method at all.
        assert identity(SimpleNamespace(provides_cold_page_codec=True)) is None
        named = SimpleNamespace(
            cold_page_encoding_fingerprint=lambda: "quantization_for_cold_page-ab"
        )
        assert identity(named) == "quantization_for_cold_page-ab"
