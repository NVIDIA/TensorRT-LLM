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
"""Which speculative configs may run next to a KV connector.

Speculative-prefill-only mode needs a one-model drafter (MTP or EAGLE3), a
disaggregated context server on KVCacheManagerV2, and a connector whose worker
and scheduler both declare `supports_speculative_prefill`. `mooncake-store` is
the connector shipped with such declarations.
"""

from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    KvCacheConnectorScheduler,
    KvCacheConnectorWorker,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
    StoreRole,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
)
from tensorrt_llm._torch.pyexecutor.py_executor import _validate_connector_admission
from tensorrt_llm._torch.pyexecutor.py_executor_creator import (
    _connector_runs_speculative_prefill_only,
    _create_kv_connector_manager,
    _refuse_speculation_next_to_connector,
    _validate_speculative_connector_role,
)
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    Eagle3DecodingConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    SADecodingConfig,
    SpeculativeConfig,
)

pytestmark = pytest.mark.cpu_only

DISAGG = CacheTransceiverConfig(backend="DEFAULT")


class _Declaring:
    supports_speculative_prefill = True


class _Plain:
    pass


def _mtp_eagle() -> MTPDecodingConfig:
    config = MTPDecodingConfig(max_draft_len=1)
    assert config.spec_dec_mode.is_mtp_eagle_one_model()
    return config


def _mtp_vanilla() -> MTPDecodingConfig:
    # `num_nextn_predict_layers=2` would leave the mode at MTP-Eagle.
    config = MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)
    assert config.spec_dec_mode.is_mtp_vanilla()
    return config


def _eagle3() -> Eagle3DecodingConfig:
    config = Eagle3DecodingConfig(max_draft_len=3, speculative_model="draft")
    assert config.spec_dec_mode.is_eagle3_one_model()
    return config


MOONCAKE = (MooncakeStoreConnectorWorker, MooncakeStoreConnectorScheduler)


@pytest.mark.parametrize("use_v2", [True, "auto"], ids=["v2", "auto"])
@pytest.mark.parametrize(
    "connector_classes",
    [(_Declaring, _Declaring), MOONCAKE],
    ids=["declaring", "mooncake_store"],
)
@pytest.mark.parametrize(
    "make_spec_config",
    [_mtp_eagle, _mtp_vanilla, _eagle3],
    ids=["mtp_eagle", "mtp_vanilla", "eagle3"],
)
def test_one_model_drafter_runs_prefill_only_on_a_declaring_disagg_connector(
    make_spec_config: Callable[[], SpeculativeConfig],
    connector_classes: tuple[type, type],
    use_v2: bool | str,
) -> None:
    worker_cls, scheduler_cls = connector_classes
    assert _connector_runs_speculative_prefill_only(
        make_spec_config(), worker_cls, scheduler_cls, DISAGG, use_v2
    )


@pytest.mark.parametrize(
    "spec_config, transceiver",
    [
        (_eagle3(), None),
        (_mtp_eagle(), None),
        (_eagle3(), CacheTransceiverConfig()),
        (NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2), DISAGG),
    ],
    ids=["eagle3_aggregated", "mtp_aggregated", "transceiver_without_backend", "ngram"],
)
def test_mooncake_store_keeps_the_refusal_off_a_disaggregated_context_server(
    spec_config: SpeculativeConfig, transceiver: CacheTransceiverConfig | None
) -> None:
    assert not _connector_runs_speculative_prefill_only(spec_config, *MOONCAKE, transceiver, True)


def test_a_capacity_role_mooncake_server_runs_mtp_with_attention_dp() -> None:
    """A disaggregated generation server lends memory and serves generation work.

    Its classes declare the mode, so one-model MTP on a disaggregated server
    selects it, and attention DP is accepted too. A role that transfers no KV is
    exempt from the context-only refusal, so generation requests are admitted.
    """
    assert _connector_runs_speculative_prefill_only(_mtp_eagle(), *MOONCAKE, DISAGG, True)
    KvCacheConnectorManager.validate_attention_dp(*MOONCAKE, pp_size=1, cp_size=1)

    # The halves as an attention-DP owner holds them, without opening a pool.
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._config = MooncakeStoreConnectorConfig(
        master_server_address="127.0.0.1:50051", role=StoreRole.CAPACITY
    )
    # `__init__` is skipped, so set what the manager's capability properties read.
    worker._host_tier_chain = False
    scheduler = object.__new__(MooncakeStoreConnectorScheduler)
    with patch(
        "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector.mpi_rank", return_value=1
    ):
        manager = KvCacheConnectorManager(
            worker, scheduler, enable_attention_dp=True, speculative_prefill_only=True
        )
    assert manager.capacity_only is True
    assert manager.speculative_prefill_only is True
    generation_request = SimpleNamespace(
        is_context_only_request=False,
        is_generation_only_request=True,
        is_dummy_request=False,
        is_attention_dp_dummy=False,
    )
    _validate_connector_admission(manager, generation_request)


@pytest.mark.parametrize(
    "spec_config, worker_cls, scheduler_cls, transceiver, use_v2",
    [
        (None, _Declaring, _Declaring, DISAGG, True),
        (MTPDecodingConfig(), _Declaring, _Declaring, DISAGG, True),
        (
            NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
            _Declaring,
            _Declaring,
            DISAGG,
            True,
        ),
        (SADecodingConfig(max_draft_len=4), _Declaring, _Declaring, DISAGG, True),
        (_eagle3(), _Declaring, _Plain, DISAGG, True),
        (_eagle3(), _Plain, _Declaring, DISAGG, True),
        (_eagle3(), KvCacheConnectorWorker, KvCacheConnectorScheduler, DISAGG, True),
        (_eagle3(), _Declaring, _Declaring, None, True),
        (_eagle3(), _Declaring, _Declaring, CacheTransceiverConfig(), True),
        (_mtp_eagle(), _Declaring, _Declaring, None, "auto"),
        (_mtp_eagle(), _Declaring, _Declaring, DISAGG, False),
        (_eagle3(), _Declaring, _Declaring, DISAGG, False),
    ],
    ids=[
        "no_spec",
        "unresolved_mtp_draft_len",
        "ngram",
        "suffix_automaton",
        "worker_only_declares",
        "scheduler_only_declares",
        "base_classes",
        "aggregated",
        "transceiver_without_backend",
        "mtp_aggregated",
        "mtp_on_v1",
        "eagle3_on_v1",
    ],
)
def test_other_combinations_keep_the_speculative_refusal(
    spec_config: SpeculativeConfig | None,
    worker_cls: type,
    scheduler_cls: type | None,
    transceiver: CacheTransceiverConfig | None,
    use_v2: bool | str,
) -> None:
    assert not _connector_runs_speculative_prefill_only(
        spec_config, worker_cls, scheduler_cls, transceiver, use_v2
    )


@pytest.mark.parametrize(
    ("role", "normalized_role"),
    [
        ("CONTEXT", "context"),
        ("Ctx0", "context"),
        ("GENERATION", "generation"),
        ("gen0", "generation"),
        ("unknown", None),
        (None, None),
    ],
)
@pytest.mark.parametrize(
    ("speculative_prefill_only", "capacity_only"),
    [(True, False), (False, False), (True, True)],
    ids=["speculative_prefill", "not_speculative", "capacity_only"],
)
def test_speculative_role_checked_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    role: str | None,
    normalized_role: str | None,
    capacity_only: bool,
    speculative_prefill_only: bool,
) -> None:
    if role is None:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    connector = SimpleNamespace(
        speculative_prefill_only=speculative_prefill_only, capacity_only=capacity_only
    )
    restricted = speculative_prefill_only and not capacity_only
    if normalized_role == "generation" and restricted:
        with pytest.raises(ValueError, match="generation"):
            _validate_speculative_connector_role(connector)
    else:
        with patch("tensorrt_llm._torch.pyexecutor.py_executor_creator.logger.warning") as warning:
            _validate_speculative_connector_role(connector)
        assert warning.called is (normalized_role is None and restricted)


@pytest.mark.parametrize(
    "make_spec_config, refused",
    [
        (
            lambda: SimpleNamespace(max_draft_len=7, spec_dec_mode=SpeculativeDecodingMode.DSPARK),
            False,
        ),
        (_eagle3, True),
        (_mtp_eagle, True),
    ],
    ids=["dspark", "eagle3", "mtp_eagle"],
)
def test_a_context_only_connector_exempts_only_dspark(
    make_spec_config: Callable[[], SpeculativeConfig], refused: bool
) -> None:
    """A KV-moving connector on a context-only server runs next to DSpark only; EAGLE3 and MTP
    still need a connector that declares supports_speculative_prefill."""
    connector = SimpleNamespace(context_only=True, capacity_only=False)
    if refused:
        with pytest.raises(NotImplementedError, match="DSpark"):
            _refuse_speculation_next_to_connector(make_spec_config(), True, False, connector)
    else:
        _refuse_speculation_next_to_connector(make_spec_config(), True, False, connector)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("moving", NotImplementedError),
        ("injected", NotImplementedError),
        ("undeclared", NotImplementedError),
        ("mooncake_capacity", NotImplementedError),
        ("mooncake_context", NotImplementedError),
        ("capacity_only", None),
        ("context_only", None),
        ("speculative_prefill", None),
        ("cold_pages", None),
        ("codec_observer", None),
        ("codec_shrinker", ValueError),
        ("codec_unknown", ValueError),
        ("codec_peer_mismatch", ValueError),
        ("callback_error", ValueError),
        ("installation_error", ValueError),
        ("peer_callback_error", RuntimeError),
        ("peer_installation_error", RuntimeError),
        ("peer_error", RuntimeError),
        ("worker_error", ValueError),
        ("scheduler_error", ValueError),
    ],
)
def test_compression_connector_admission(case, error):
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor import py_executor_creator as creator
    from tensorrt_llm._torch.pyexecutor.connectors.registry import CONNECTOR_REGISTRY
    from tensorrt_llm._torch.pyexecutor.resource_manager import (
        KVCacheCompressionManager,
        ResourceManagerType,
    )

    config = SimpleNamespace(
        algorithm="triattention", changes_physical_kv_length=case != "cold_pages"
    )
    module_name = "test_connector"
    if case.startswith("mooncake"):
        module_name = CONNECTOR_REGISTRY["mooncake-store"]["connector_module"]
    args = SimpleNamespace(
        kv_cache_compression_config=config,
        kv_cache_config=SimpleNamespace(use_kv_cache_manager_v2=True, max_attention_window=None),
        kv_connector_config=SimpleNamespace(
            connector_module=module_name,
            connector_worker_class="Worker",
            connector_scheduler_class="Scheduler",
            context_only=case in ("context_only", "mooncake_context"),
        ),
        extra_resource_managers={},
        max_beam_width=1,
        scheduler_config=Mock(),
    )
    if case in ("injected", "undeclared"):
        injected = SimpleNamespace(config=config if case == "injected" else None)
        args.extra_resource_managers[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER] = injected
        args.kv_cache_compression_config = None
    if case.startswith("codec_"):
        config.algorithm = "quantization_for_cold_page"
        config.changes_physical_kv_length = False
        observer = (
            None
            if case == "codec_unknown"
            else SimpleNamespace(changes_physical_kv_length=case == "codec_shrinker")
        )
        args.extra_resource_managers[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER] = (
            KVCacheCompressionManager(observer)
        )
    mapping = SimpleNamespace(world_size=2, enable_attention_dp=False)
    module = Mock()
    worker = module.Worker.return_value
    worker.capacity_only = (
        case in ("capacity_only", "mooncake_capacity", "peer_error")
        or "callback" in case
        or "installation" in case
        or case.startswith("codec_")
    )
    engine = Mock()
    if case == "callback_error":
        worker.register_forward_pass_callable.side_effect = ValueError(case)
    if case == "installation_error":
        engine.register_forward_pass_callable.side_effect = [ValueError(case), None]
    if case == "worker_error":
        module.Worker.side_effect = ValueError(case)
    if case == "scheduler_error":
        module.Scheduler.side_effect = ValueError(case)
    with (
        patch.object(Distributed, "get") as group,
        patch.object(creator.tensorrt_llm, "mpi_rank", return_value=0),
        patch.object(
            creator,
            "_connector_runs_speculative_prefill_only",
            return_value=case == "speculative_prefill",
        ),
        patch.object(creator, "_validate_speculative_connector_role"),
        patch.object(creator, "KvCacheConnectorManager") as manager,
        patch.object(creator.importlib, "import_module", return_value=module),
    ):
        manager.return_value = SimpleNamespace(
            capacity_only=worker.capacity_only,
            enable_attention_dp=False,
            context_only=args.kv_connector_config.context_only,
            speculative_prefill_only=case == "speculative_prefill",
            shutdown=worker.shutdown,
        )
        vote = group.return_value.allreduce
        peer_failure = {
            "peer_error": 2,
            "peer_callback_error": 3,
            "peer_installation_error": 4,
        }.get(case)
        vote.side_effect = lambda failed, **kw: failed or vote.call_count == peer_failure
        group.return_value.broadcast.side_effect = (
            lambda hooks, **kw: None if case == "codec_peer_mismatch" else hooks
        )
        with ExitStack() as rollback:

            def create():
                return _create_kv_connector_manager(args, mapping, None, None, engine, rollback)

            if error:
                with pytest.raises(error):
                    create()
                if case != "worker_error":
                    worker.shutdown.assert_called_once()
                if "installation" not in case:
                    engine.register_forward_pass_callable.assert_not_called()
                else:
                    engine.register_forward_pass_callable.assert_called_with(None)
            else:
                assert create() is manager.return_value
                worker.shutdown.assert_not_called()
                engine.register_forward_pass_callable.assert_called_once_with(
                    worker.register_forward_pass_callable.return_value
                )
        if not error:
            # A later startup failure before executor handoff still owns cleanup.
            worker.shutdown.assert_called_once()
            engine.register_forward_pass_callable.assert_called_with(None)
        assert vote.call_args.args[0] == int(error is not None and not peer_failure)


def test_scheduler_failure_releases_a_worker_that_finishes_later():
    from threading import Event

    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _create_connector_pair

    started, release, closed = Event(), Event(), Event()

    def worker(args):
        started.set()
        assert release.wait(5)
        return SimpleNamespace(shutdown=closed.set)

    def scheduler(args):
        assert started.wait(5)
        raise ValueError("scheduler failed")

    try:
        with pytest.raises(ValueError, match="scheduler failed"):
            _create_connector_pair(worker, scheduler, None)
    finally:
        release.set()
    assert closed.wait(5)
