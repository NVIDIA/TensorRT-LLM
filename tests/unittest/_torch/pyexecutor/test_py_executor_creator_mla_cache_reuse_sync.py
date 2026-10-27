# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import sys
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    MultimodalModelMixin,
    make_multimodal_encoder_model_config,
)
from tensorrt_llm._torch.pyexecutor import py_executor_creator
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.py_executor_creator import (
    _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS,
    _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS,
    _fp4_mla_block_reuse_blocker,
    _validate_fp4_mla_chunk_unit,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    ContextChunkingPolicy,
    ExecutorMemoryType,
    MTPDecodingConfig,
    MultimodalConfig,
    SleepConfig,
    TorchLlmArgs,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

pytestmark = pytest.mark.cpu_only


def test_executor_creation_stage_metric_names_are_descriptive():
    """Verify executor creation stages use the expected public metric names."""
    assert py_executor_creator._ExecutorMemoryMonitor.creation_stage_metric_names == {
        ExecutorMemoryType.SAMPLER: "sampler_creation_seconds",
        ExecutorMemoryType.DRAFTER: "speculative_drafter_creation_seconds",
        ExecutorMemoryType.GUIDED_DECODER: "guided_decoder_creation_seconds",
        ExecutorMemoryType.SPEC_RESOURCES: (
            "speculative_decoding_resource_manager_creation_seconds"
        ),
        ExecutorMemoryType.INIT_KV_CACHE: "initial_kv_cache_creation_seconds",
        ExecutorMemoryType.INIT_EXTRA_RESOURCES: (
            "initial_py_executor_creation_seconds_for_kv_cache_estimation"
        ),
        ExecutorMemoryType.MODEL_EXTRA: "kv_cache_capacity_configuration_seconds",
        ExecutorMemoryType.EXTRA_RESOURCES: "final_py_executor_creation_seconds",
        ExecutorMemoryType.KV_CACHE: "final_kv_cache_creation_seconds",
        ExecutorMemoryType.MODEL_ENGINE_MAIN: "model_engine_creation_seconds",
    }


class _DummyCalibrator:
    """Mock calibrator for testing that bypasses actual calibration logic."""

    def init(self, *args, **kwargs):
        """Initialize calibrator (no-op)."""
        return None

    def maybe_wrap_model(self, model):
        """Wrap model (no-op, returns model unchanged)."""
        return model


class _DummyResourceManager:
    """Mock resource manager that stores and retrieves resource instances by type."""

    def __init__(self, resources):
        """Initialize with resource dictionary.

        Args:
            resources: Dict mapping ResourceManagerType to resource instances.
        """
        self._resources = resources

    def get_resource_manager(self, resource_type):
        """Retrieve resource by type.

        Args:
            resource_type: ResourceManagerType enum value.

        Returns:
            Resource instance or None if not found.
        """
        return self._resources.get(resource_type)


class _DummyPyExecutor:
    """Mock PyExecutor that stores resource manager and model engine references."""

    def __init__(self, resources, model_engine, peft_cache_config, execution_stream):
        """Initialize mock executor.

        Args:
            resources: Dict of resource managers.
            model_engine: Model engine instance.
            peft_cache_config: PEFT cache configuration.
            execution_stream: CUDA stream for execution.
        """
        self.resource_manager = _DummyResourceManager(resources)
        self.model_engine = model_engine
        self.metrics = {}
        self.peft_cache_config = peft_cache_config
        self.execution_stream = execution_stream
        self.started = False
        self.closed = False
        self._resources_released = False
        self.device_id = 0

    def shutdown(self):
        self.closed = True

    def rebind_resources(self, resources):
        self.resource_manager = resources

    def start_worker(self):
        """Mark executor as started."""
        self.started = True


class _DummyKvCacheCreator:
    """Mock KV cache creator that builds a dummy KV cache manager with reuse settings."""

    _is_kv_cache_manager_v2 = False

    def __init__(self, **kwargs):
        """Initialize with KV cache configuration.

        Args:
            **kwargs: Keyword args including max_seq_len, kv_cache_config, execution_stream.
        """
        self._max_seq_len = kwargs["max_seq_len"]
        self._kv_cache_config = kwargs["kv_cache_config"]
        self._execution_stream = kwargs["execution_stream"]

    def try_prepare_estimation(self, encoder_profile_scope=None):
        """Skip estimation phase (no-op)."""
        return False

    def can_reuse_kv_cache_manager_after_estimation(self, resources, final_max_seq_len):
        """Default test double does not use in-place expansion."""
        return False

    def release_encoder_profile_output(self):
        """No multimodal profiling output is retained."""

    def build_managers(self, resources, estimating_kv_cache):
        """Build KV cache manager with reuse configuration.

        Args:
            resources: Dict to store created managers.
            estimating_kv_cache: Whether in estimation mode (unused).
        """
        del estimating_kv_cache
        resources[ResourceManagerType.KV_CACHE_MANAGER] = SimpleNamespace(
            enable_block_reuse=self._kv_cache_config.enable_block_reuse,
            _stream=self._execution_stream,
        )

    def close_remote_donor(self, error=None):
        """No remote donation is started (no-op)."""


class _DummyModelEngine:
    """Mock model engine that exposes attention runtime features and model configuration."""

    def __init__(
        self,
        *,
        attn_runtime_features,
        kv_cache_quant_algo,
        attn_backend="TRTLLM",
        sparse_algorithm=None,
        enable_flash_mla=False,
        max_seq_len=128,
        is_hybrid_linear_model=False,
    ):
        """Initialize with runtime features and quantization algorithm.

        Args:
            attn_runtime_features: AttentionRuntimeFeatures instance.
            kv_cache_quant_algo: Quantization algorithm for KV cache.
            attn_backend: Attention backend selected for the model.
            sparse_algorithm: Optional sparse-attention algorithm name.
            enable_flash_mla: Whether to emulate the FlashMLA block-size override.
            max_seq_len: Effective sequence length reported by the model engine.
            is_hybrid_linear_model: Whether to attach a recurrent-state target declaration.
        """
        from tensorrt_llm._torch.recurrent_state_spec import (
            LayerKind,
            LayerStateSpec,
            RecurrentStateSpec,
        )

        self.warmup_purpose = None
        self.moe_load_balancer = None
        self.attn_runtime_features = attn_runtime_features
        self.metrics = {}
        self.max_seq_len = max_seq_len
        self.max_num_tokens = 128
        self.max_num_seq_slots = 4
        sparse_attention_config = (
            SimpleNamespace(algorithm=sparse_algorithm) if sparse_algorithm is not None else None
        )
        spec = (
            RecurrentStateSpec(layers=(LayerStateSpec(kind=LayerKind.RECURRENT),))
            if is_hybrid_linear_model
            else None
        )
        target = (
            type(
                "RecurrentTarget",
                (),
                {"get_recurrent_state_spec": staticmethod(lambda cfg, *, quant_config=None: spec)},
            )
            if is_hybrid_linear_model
            else None
        )
        self.model = SimpleNamespace(
            model_config=SimpleNamespace(
                attn_backend=attn_backend,
                sparse_attention_config=sparse_attention_config,
                enable_flash_mla=enable_flash_mla,
                is_generation=True,
                is_encoder_decoder=False,
                modeling_v2_target=target,
                pretrained_config=SimpleNamespace(
                    architectures=["UnregisteredDummyForCausalLM"],
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                ),
                quant_config=QuantConfig(
                    kv_cache_quant_algo=(
                        None if kv_cache_quant_algo == QuantAlgo.NO_QUANT else kv_cache_quant_algo
                    )
                ),
            ),
            vocab_size_padded=32000,
        )

    def set_warmup_purpose(self, purpose):
        """Record the label the creator gives the following warmup passes."""
        self.warmup_purpose = purpose


def _make_llm_args():
    """Create minimal LLM arguments for executor initialization.

    Returns:
        SimpleNamespace with all required LLM configuration fields.
    """
    kv_cache_config = SimpleNamespace(
        enable_block_reuse=True,
        enable_partial_reuse=False,
        tokens_per_block=32,
        max_attention_window=None,
        mamba_state_config=SimpleNamespace(
            periodic_snapshot_interval=256,
            additional_snapshot_offsets_from_start=[],
            additional_snapshot_offsets_from_end=[],
        ),
    )
    scheduler_config = SimpleNamespace(
        gen_preemption=None,
        context_chunking_policy=None,
        capacity_scheduler_policy=None,
    )

    return SimpleNamespace(
        env_overrides=None,
        garbage_collection_gen0_threshold=0,
        lora_config=None,
        kv_connector_config=None,
        scheduler_config=scheduler_config,
        peft_cache_config=SimpleNamespace(),
        kv_cache_config=kv_cache_config,
        decoding_config=None,
        guided_decoding_backend=None,
        custom_tokenizer=None,
        trust_remote_code=False,
        mm_encoder_only=False,
        enable_chunked_prefill=False,
        sparse_attention_config=None,
        attn_backend="TRTLLM",
        speculative_config=None,
        disable_overlap_scheduler=True,
        sleep_config=None,
        cache_transceiver_config=None,
        dwdp_config=None,
        store_host_donor=None,
        layer_wise_benchmarks_config=SimpleNamespace(
            calibration_mode=None,
            calibration_file_path=None,
            calibration_layer_indices=None,
        ),
        cuda_graph_config=None,
        parallel_config=SimpleNamespace(to_mapping=lambda: SimpleNamespace(), world_size=1),
        memory_monitor_config=None,
        get_runtime_sizes=lambda: (1, 128, 128, 4),
    )


def _run_create_py_executor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sm_version: int,
    kv_cache_quant_algo: QuantAlgo,
    sparse_algorithm: str | None = None,
    attn_backend: str = "TRTLLM",
    cache_transceiver_config: CacheTransceiverConfig | None = None,
    enable_flash_mla: bool = False,
    model_max_seq_len: int = 128,
    enable_chunked_prefill: bool = False,
    is_hybrid_linear_model: bool = False,
    ctx_chunk_configs: list | None = None,
    kv_cache_creator_cls: type[_DummyKvCacheCreator] = _DummyKvCacheCreator,
    is_mla_model: bool = True,
    call_log: list[str] | None = None,
) -> tuple[bool, bool, bool]:
    """Execute create_py_executor with mocked dependencies and return MLA runtime flags.

    Mocks all external dependencies (model engine, resource managers, etc.) to isolate
    executor creation logic and verify that KV cache reuse configuration is synchronized
    with attention runtime metadata across fallback paths.

    Args:
        monkeypatch: pytest fixture for mocking.
        sm_version: CUDA SM version to simulate (e.g., 89, 90).
        kv_cache_quant_algo: Quantization algorithm to use (e.g., NO_QUANT, INT8).
        sparse_algorithm: Optional sparse-attention algorithm name.
        attn_backend: Attention backend to configure.
        cache_transceiver_config: Optional transceiver configuration to mutate.
        enable_flash_mla: Whether to emulate the FlashMLA block-size override.
        model_max_seq_len: Effective sequence length reported by the model engine.
        enable_chunked_prefill: Whether to request MLA chunked prefill support.
        is_hybrid_linear_model: Whether to emulate a hybrid linear model.
        ctx_chunk_configs: Optional list that receives the executor chunk config.
        kv_cache_creator_cls: Mock cache creator, including optional capacity estimation.
        is_mla_model: Whether the model uses MLA.
        call_log: Optional list that receives the calls of
            ``start_sampling_module_build`` and ``ModelEngine``, in order.

    Returns:
        Tuple of (kv_cache_reuse_flag, runtime_cache_reuse_flag,
        runtime_chunked_prefill_flag) from created executor.
    """
    llm_args = _make_llm_args()
    llm_args.attn_backend = attn_backend
    llm_args.cache_transceiver_config = cache_transceiver_config
    llm_args.enable_chunked_prefill = enable_chunked_prefill
    fake_mapping = SimpleNamespace(
        rank=0,
        world_size=1,
        tp_size=1,
        pp_size=1,
        has_pp=lambda: False,
        has_cp_helix=lambda: False,
        enable_attention_dp=False,
        is_last_pp_rank=lambda: True,
    )

    def _record(call: str) -> None:
        if call_log is not None:
            call_log.append(call)

    monkeypatch.setattr(
        py_executor_creator,
        "_load_config_and_create_checkpoint_loader",
        lambda llm_args, checkpoint_dir: (llm_args, None, True),
    )
    monkeypatch.setattr(
        py_executor_creator,
        "start_sampling_module_build",
        lambda: _record("start_sampling_module_build"),
    )
    monkeypatch.setattr(py_executor_creator, "_get_mapping", lambda _: fake_mapping)
    monkeypatch.setattr(
        py_executor_creator.Distributed, "get", staticmethod(lambda mapping: SimpleNamespace())
    )
    monkeypatch.setattr(py_executor_creator, "get_calibrator", lambda: _DummyCalibrator())
    monkeypatch.setattr(
        py_executor_creator, "instantiate_sampler", lambda *args, **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(
        py_executor_creator, "get_spec_resource_manager", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(py_executor_creator, "get_spec_drafter", lambda *args, **kwargs: None)
    adjust_torch_mem_fraction = Mock()
    monkeypatch.setattr(
        py_executor_creator, "_adjust_torch_mem_fraction", adjust_torch_mem_fraction
    )
    monkeypatch.setattr(py_executor_creator, "log_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(py_executor_creator, "is_mla", lambda _: is_mla_model)
    monkeypatch.setattr(py_executor_creator, "get_sm_version", lambda: sm_version)
    monkeypatch.setattr(py_executor_creator, "KvCacheCreator", kv_cache_creator_cls)

    monkeypatch.setattr(py_executor_creator.torch.cuda, "mem_get_info", lambda: (2 << 30, 4 << 30))
    monkeypatch.setattr(py_executor_creator.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(py_executor_creator.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(py_executor_creator.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        py_executor_creator.torch.cuda, "memory_stats", lambda: {"allocated_bytes.all.current": 0}
    )
    monkeypatch.setattr(
        py_executor_creator.torch.cuda, "Stream", lambda: SimpleNamespace(cuda_stream=123)
    )

    def _create_model_engine(**kwargs):
        _record("ModelEngine")
        return _DummyModelEngine(
            attn_runtime_features=kwargs["attn_runtime_features"],
            kv_cache_quant_algo=kv_cache_quant_algo,
            attn_backend=attn_backend,
            sparse_algorithm=sparse_algorithm,
            enable_flash_mla=enable_flash_mla,
            max_seq_len=model_max_seq_len,
            is_hybrid_linear_model=is_hybrid_linear_model,
        )

    monkeypatch.setattr(py_executor_creator, "ModelEngine", _create_model_engine)

    created_executors = []

    def _create_py_executor_instance(**kwargs):
        if ctx_chunk_configs is not None:
            ctx_chunk_configs.append(kwargs["ctx_chunk_config"])
        executor = _DummyPyExecutor(
            resources=kwargs["resources"],
            model_engine=kwargs["model_engine"],
            peft_cache_config=kwargs["peft_cache_config"],
            execution_stream=kwargs["execution_stream"],
        )
        created_executors.append(executor)
        return executor

    def _create_py_executor_resources(**kwargs):
        if ctx_chunk_configs is not None:
            ctx_chunk_configs.append(kwargs["ctx_chunk_config"])
        return _DummyResourceManager(kwargs["resources"])

    monkeypatch.setattr(
        py_executor_creator, "create_py_executor_instance", _create_py_executor_instance
    )
    monkeypatch.setattr(
        py_executor_creator, "create_py_executor_resources", _create_py_executor_resources
    )

    py_executor = py_executor_creator.create_py_executor(
        llm_args=llm_args,
        checkpoint_dir=None,
    )
    assert isinstance(py_executor, _DummyPyExecutor)
    assert created_executors == [py_executor]
    adjust_torch_mem_fraction.assert_called_once_with(
        None,
        use_reclaimable_memory=kv_cache_creator_cls._is_kv_cache_manager_v2
    )
    kv_cache_manager = py_executor.resource_manager.get_resource_manager(
        ResourceManagerType.KV_CACHE_MANAGER
    )

    return (
        kv_cache_manager.enable_block_reuse,
        py_executor.model_engine.attn_runtime_features.cache_reuse,
        py_executor.model_engine.attn_runtime_features.chunked_prefill,
    )


@pytest.mark.parametrize("is_v2", [False, True], ids=["v1", "v2"])
def test_allocator_option_follows_resolved_kv_cache_manager(
    monkeypatch: pytest.MonkeyPatch, is_v2: bool
) -> None:
    """Executor creation forwards the resolved manager's allocator option."""
    monkeypatch.setattr(_DummyKvCacheCreator, "_is_kv_cache_manager_v2", is_v2)
    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
    )


@pytest.mark.parametrize("requires_encoder_features", [False, True])
@pytest.mark.parametrize("requested_reuse", [False, True])
@pytest.mark.parametrize("wrapped_model", [False, True])
def test_encoder_reuse_override_syncs_config_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
    requires_encoder_features: bool,
    requested_reuse: bool,
    wrapped_model: bool,
) -> None:
    """Resolve feature-encoder reuse before cache construction and telemetry."""
    llm_args = _make_llm_args()
    llm_args.kv_cache_config.enable_block_reuse = requested_reuse
    monkeypatch.setattr(sys.modules[__name__], "_make_llm_args", lambda: llm_args)
    monkeypatch.setattr(
        _DummyModelEngine,
        "input_processor",
        SimpleNamespace(requires_encoder_features=requires_encoder_features),
        raising=False,
    )

    def prepare_model(self: _DummyCalibrator, model: SimpleNamespace) -> SimpleNamespace:
        model.model_config.is_encoder_decoder = True
        if wrapped_model:
            return SimpleNamespace(
                _orig_mod=model,
                model_config=model.model_config,
                vocab_size_padded=model.vocab_size_padded,
            )
        return model

    monkeypatch.setattr(_DummyCalibrator, "maybe_wrap_model", prepare_model)
    manager_reuse, runtime_reuse, _ = _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        is_mla_model=False,
    )

    expected_reuse = requested_reuse and not requires_encoder_features
    assert llm_args.kv_cache_config.enable_block_reuse is expected_reuse
    assert manager_reuse is expected_reuse
    assert runtime_reuse is expected_reuse


def test_sampling_module_build_starts_before_the_model_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generation model starts the sampling module build before its model engine."""
    calls: list[str] = []
    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        is_mla_model=False,
        call_log=calls,
    )

    assert calls == ["start_sampling_module_build", "ModelEngine"]


def test_non_generation_model_starts_no_sampling_module_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that does not generate gets its encoder executor without a sampling module build."""
    calls: list[str] = []
    encoder_executor = object()
    monkeypatch.setattr(
        py_executor_creator,
        "_load_config_and_create_checkpoint_loader",
        lambda llm_args, checkpoint_dir: (llm_args, None, False),
    )
    monkeypatch.setattr(
        py_executor_creator,
        "start_sampling_module_build",
        lambda: calls.append("start_sampling_module_build"),
    )
    monkeypatch.setattr(
        py_executor_creator,
        "_create_scheduled_encoder_executor",
        lambda *args, **kwargs: encoder_executor,
    )

    executor = py_executor_creator._create_py_executor(
        llm_args=_make_llm_args(),
        _startup_timer=py_executor_creator._StartupTimer("executor_creation"),
        model_engine_slot=[None],
        startup_cleanup=ExitStack(),
        creation_metrics={},
    )

    assert executor is encoder_executor
    assert calls == []


def test_move_model_engine_metrics_moves_and_clears() -> None:
    """Verify engine metrics are exposed by the executor and cleared at source."""
    py_executor = object.__new__(PyExecutor)
    py_executor._metrics = {}
    model_engine = SimpleNamespace(metrics={"total_warmup_seconds": 2.5})

    py_executor_creator._move_model_engine_metrics(py_executor, model_engine, "initial")
    assert model_engine.metrics == {}

    model_engine.metrics["total_warmup_seconds"] = 3.5
    py_executor_creator._move_model_engine_metrics(py_executor, model_engine, "final")

    assert py_executor.metrics == {
        "initial_model_engine": {"total_warmup_seconds": 2.5},
        "final_model_engine": {"total_warmup_seconds": 3.5},
    }
    assert model_engine.metrics == {}


def test_total_py_executor_creation_metric_finishes_on_success_and_error(monkeypatch) -> None:
    """Verify creation timing finishes on errors and completed metrics attach on success."""
    captured_metrics = None

    @contextmanager
    def _timing_metric(metric_name, metrics):
        nonlocal captured_metrics
        captured_metrics = metrics
        try:
            yield
        finally:
            metrics[metric_name] = 1.5

    def _raise_during_creation(**kwargs):
        raise RuntimeError("creation failed")

    monkeypatch.setattr(py_executor_creator, "timing_metric", _timing_metric)
    monkeypatch.setattr(py_executor_creator, "_create_py_executor", _raise_during_creation)

    llm_args = SimpleNamespace(
        memory_monitor_config=None, parallel_config=SimpleNamespace(world_size=1)
    )
    with pytest.raises(RuntimeError, match="creation failed"):
        py_executor_creator.create_py_executor(llm_args)

    assert captured_metrics == {"total_py_executor_creation_seconds": 1.5}

    py_executor = object.__new__(PyExecutor)
    py_executor._metrics = {"worker_start_seconds": 0.25}
    py_executor.device_id = 0

    def _return_executor(*, creation_metrics: dict[str, float], **kwargs: object) -> PyExecutor:
        assert "total_py_executor_creation_seconds" not in creation_metrics
        creation_metrics["model_engine_creation_seconds"] = 1.0
        return py_executor

    monkeypatch.setattr(py_executor_creator, "_create_py_executor", _return_executor)
    result = py_executor_creator.create_py_executor(llm_args)

    assert result is py_executor
    assert result.metrics == {
        "worker_start_seconds": 0.25,
        "model_engine_creation_seconds": 1.0,
        "total_py_executor_creation_seconds": 1.5,
    }


@pytest.mark.parametrize(
    ("failure_stage", "compiled_encoder", "sleep_enabled", "profile_state"),
    [
        pytest.param("manager", False, False, "enabled", id="manager"),
        pytest.param("executor", False, False, "enabled", id="executor"),
        pytest.param("manager", False, True, "enabled", id="eager_sleep"),
        pytest.param("manager", True, True, "enabled", id="compiled_encoder_parallel"),
        pytest.param("manager", False, True, "skip_estimation", id="skip_estimation"),
        pytest.param("manager", False, True, "disabled", id="disabled_encoder"),
        pytest.param("manager", False, True, "no_encoder", id="no_encoder"),
        pytest.param("manager", False, True, "vanilla", id="vanilla"),
    ],
)
def test_executor_startup_releases_encoder_profile_after_failure(
    monkeypatch, failure_stage, compiled_encoder, sleep_enabled, profile_state
):
    memory_scopes = []
    entered_memory_scopes = []

    @contextmanager
    def record_memory_scope(stage, _restore_mode):
        entered_memory_scopes.append(stage)
        memory_scopes.append(stage)
        try:
            yield SimpleNamespace()
        finally:
            memory_scopes.pop()

    class InputProcessor:
        def get_mm_max_tokens_per_item(self, max_num_encoder_tokens=None):
            return {"image": 4}

        def get_dummy_mm_data(self, *, max_num_encoder_tokens, mm_counts, dtype):
            return {"image": {"item_count": mm_counts["image"]}}

    class Model(MultimodalModelMixin, torch.nn.Module):
        dtype = torch.float32
        mm_encoder = object()
        supports_mm_encoder_data_parallel = True

        def __init__(self):
            super().__init__()
            self.model_config = ModelConfig(
                pretrained_config=PretrainedConfig(
                    vocab_size=128,
                    hidden_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=128,
                ),
                attn_backend="TRTLLM",
                # As the model loader copies it from the LLM arguments below.
                disable_mm_encoder=profile_state == "disabled",
                multimodal_config=MultimodalConfig(
                    encoder_cache_max_bytes=0,
                    encoder_data_parallel_size=1 if compiled_encoder else None,
                ),
            )
            if compiled_encoder:
                make_multimodal_encoder_model_config(self.model_config)
            self.encoder_resident_tensor = None
            self.encoder_tensor_scope = None

        def encode_multimodal_inputs(self, multimodal_params):
            self.encoder_resident_tensor = torch.zeros((2, 128), dtype=self.dtype)
            self.encoder_tensor_scope = memory_scopes[-1] if memory_scopes else None
            return self.encoder_resident_tensor

    model = Model()
    if profile_state == "no_encoder":
        model.mm_encoder = None
    if profile_state == "vanilla":
        model.model_config.attn_backend = "VANILLA"
    if profile_state == "skip_estimation":
        monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    executor_model = torch.compile(model, backend="eager") if compiled_encoder else model
    if compiled_encoder:
        assert getattr(executor_model, "_orig_mod") is model
        assert not isinstance(executor_model, MultimodalModelMixin)
    llm_args = TorchLlmArgs(
        model="dummy",
        checkpoint_format="HF",
        max_batch_size=2,
        max_num_tokens=4,
        max_seq_len=128,
        enable_chunked_prefill=False,
        disable_overlap_scheduler=True,
        disable_mm_encoder=profile_state == "disabled",
        multimodal_config=model.model_config.multimodal_config,
        sleep_config=SleepConfig() if sleep_enabled else None,
    )

    def create_model_engine(**kwargs):
        return SimpleNamespace(
            model=executor_model,
            input_processor=InputProcessor(),
            encoder_batch_size=2,
            encoder_max_num_tokens=8,
            batch_size=2,
            max_seq_len=128,
            max_num_tokens=4,
            max_num_seq_slots=2,
            max_cuda_graph_batch_size=2,
            attn_runtime_features=kwargs["attn_runtime_features"],
            mm_encoder_cache=None,
            metrics={},
            moe_load_balancer=None,
            set_warmup_purpose=lambda purpose: None,
            spec_config=None,
        )

    output_refs = []
    construction_error = RuntimeError(f"{failure_stage} construction failed")

    def build_managers(creator, resources, estimating_kv_cache):
        assert estimating_kv_cache == (profile_state not in {"skip_estimation", "vanilla"})
        if profile_state == "enabled":
            assert isinstance(creator._encoder_profile_output, torch.Tensor)
            output_refs.append(weakref.ref(creator._encoder_profile_output))
        else:
            assert creator._encoder_profile_output is None
        if failure_stage == "manager":
            raise construction_error

    def create_executor(**kwargs):
        assert output_refs[0]() is not None
        raise construction_error

    monkeypatch.setattr(
        py_executor_creator,
        "_load_config_and_create_checkpoint_loader",
        lambda args, checkpoint_dir: (args, None, True),
    )
    monkeypatch.setattr(py_executor_creator, "start_sampling_module_build", lambda: None)
    monkeypatch.setattr(py_executor_creator, "_get_mapping", lambda mapping: mapping)
    monkeypatch.setattr(py_executor_creator.Distributed, "get", lambda mapping: SimpleNamespace())
    monkeypatch.setattr(py_executor_creator, "ModelEngine", create_model_engine)
    monkeypatch.setattr(py_executor_creator, "virtual_memory_scope", record_memory_scope)
    monkeypatch.setattr(py_executor_creator, "get_calibrator", lambda: _DummyCalibrator())
    monkeypatch.setattr(py_executor_creator, "instantiate_sampler", lambda *args, **kwargs: None)
    monkeypatch.setattr(KvCacheCreator, "build_managers", build_managers)
    monkeypatch.setattr(py_executor_creator, "create_py_executor_instance", create_executor)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: SimpleNamespace(cuda_stream=123))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 << 30, 4 << 30))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {"allocated_bytes.all.current": 0, "allocated_bytes.all.peak": 0},
    )
    monkeypatch.setattr(MultimodalParams, "to_device", lambda self, *args, **kwargs: self)
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.get_sm_version", lambda: 90)
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.prefer_pinned", lambda: False)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.discard_nccl_window_tensor_outputs",
        lambda inputs: nullcontext(),
    )

    with pytest.raises(RuntimeError) as raised:
        py_executor_creator.create_py_executor(llm_args)

    assert raised.value is construction_error
    assert raised.value.__traceback__ is not None
    if profile_state == "enabled":
        assert len(output_refs) == 1
        assert output_refs[0]() is None
        assert isinstance(model.encoder_resident_tensor, torch.Tensor)
        expected_scope = ExecutorMemoryType.MODEL_EXTRA.value if sleep_enabled else None
        assert model.encoder_tensor_scope == expected_scope
    else:
        assert output_refs == []
        assert model.encoder_resident_tensor is None
        assert ExecutorMemoryType.MODEL_EXTRA.value not in entered_memory_scopes
    assert memory_scopes == []


@pytest.mark.parametrize("failing_step", [None, "synchronize", "release"])
def test_a_failed_construction_releases_host_resident_weights(monkeypatch, failing_step) -> None:
    steps, errors = [], []

    def _step(name):
        def run():
            steps.append(name)
            if name == failing_step:
                raise RuntimeError(f"{name} failed")

        return run

    module = SimpleNamespace(release_host_resident_weights=_step("release"))
    construction_error = RuntimeError("warmup failed")

    def _fail_after_building(*, model_engine_slot, **kwargs):
        model_engine_slot[0] = SimpleNamespace(model=SimpleNamespace(modules=lambda: [module]))
        raise construction_error

    monkeypatch.setattr(py_executor_creator, "_create_py_executor", _fail_after_building)
    cuda = SimpleNamespace(is_available=lambda: True, synchronize=_step("synchronize"))
    monkeypatch.setattr(py_executor_creator, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(py_executor_creator.logger, "error", errors.append)
    llm_args = SimpleNamespace(
        memory_monitor_config=None, parallel_config=SimpleNamespace(world_size=1)
    )
    with pytest.raises(RuntimeError) as raised:
        py_executor_creator.create_py_executor(llm_args)
    assert raised.value is construction_error
    # Without a completed sync the device may still read the table: no release.
    expected = ["synchronize"] if failing_step == "synchronize" else ["synchronize", "release"]
    assert steps == expected
    if failing_step is None:
        assert errors == []
    else:
        (error,) = errors
        assert f"RuntimeError: {failing_step} failed" in error


def _dense_fp4_mla_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        pretrained_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        attn_backend="TRTLLM",
        sparse_attention_config=None,
        quant_config=SimpleNamespace(quant_mode=SimpleNamespace(has_fp4_kv_cache=lambda: True)),
    )


@pytest.mark.parametrize(
    "ctx_chunk_config",
    [
        None,
        (ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 128),
        (ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 256),
        (ContextChunkingPolicy.FORCE_CHUNK, 128),
    ],
    ids=["disabled", "fcfs_128", "swa_256", "force_128"],
)
def test_fp4_mla_accepts_tile_aligned_or_disabled_chunk_unit(ctx_chunk_config) -> None:
    _validate_fp4_mla_chunk_unit(_dense_fp4_mla_model_config(), ctx_chunk_config)


def test_fp4_mla_rejects_unaligned_chunk_unit() -> None:
    # The schedulers round truncated non-final chunks to the chunk unit, so
    # the unit must cover whole FP4 quantization tiles.
    with pytest.raises(ValueError, match="multiple of 16"):
        _validate_fp4_mla_chunk_unit(
            _dense_fp4_mla_model_config(),
            (ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 72),
        )


@pytest.mark.parametrize(
    ("is_hybrid", "enable_chunked_prefill", "supported"),
    [(True, True, True), (True, False, False), (False, True, True), (False, False, True)],
)
def test_fp4_mla_block_reuse_blocker(
    is_hybrid: bool,
    enable_chunked_prefill: bool,
    supported: bool,
) -> None:
    from tensorrt_llm._torch.recurrent_state_spec import (
        LayerKind,
        LayerStateSpec,
        RecurrentStateSpec,
    )

    spec = (
        RecurrentStateSpec(layers=(LayerStateSpec(kind=LayerKind.RECURRENT),))
        if is_hybrid
        else None
    )
    target = type(
        "Target",
        (),
        {"get_recurrent_state_spec": staticmethod(lambda cfg, *, quant_config=None: spec)},
    )
    model_config = ModelConfig(
        pretrained_config=SimpleNamespace(
            architectures=["UnregisteredDummyForCausalLM"],
            num_hidden_layers=1,
            torch_dtype=torch.bfloat16,
        ),
        modeling_v2_target=target,
    )

    blocker = _fp4_mla_block_reuse_blocker(
        model_config, enable_chunked_prefill=enable_chunked_prefill
    )

    assert (blocker is None) == supported
    if not supported:
        assert "enable_chunked_prefill" in blocker


@pytest.mark.parametrize("sm_version", [100, 107])
def test_hybrid_fp4_mla_keeps_block_reuse_with_chunked_prefill(monkeypatch, sm_version):
    ctx_chunk_configs = []
    kv_cache_reuse, runtime_cache_reuse, runtime_chunked_prefill = _run_create_py_executor(
        monkeypatch,
        sm_version=sm_version,
        kv_cache_quant_algo=QuantAlgo.NVFP4,
        enable_chunked_prefill=True,
        is_hybrid_linear_model=True,
        ctx_chunk_configs=ctx_chunk_configs,
    )

    # The cached prefix is attended through the FP4 chunked-prefill
    # partitions, and snapshot-bounded chunks use the 128-token FP4 block.
    assert kv_cache_reuse is True
    assert runtime_cache_reuse is True
    assert runtime_chunked_prefill is True
    assert ctx_chunk_configs == [(ContextChunkingPolicy.FORCE_CHUNK, 128)]


@pytest.mark.parametrize(
    ("is_hybrid", "enable_chunked_prefill"),
    [(True, False)],
    ids=["hybrid_without_chunked_prefill"],
)
def test_fp4_mla_disables_unsupported_block_reuse(
    monkeypatch, is_hybrid: bool, enable_chunked_prefill: bool
):
    ctx_chunk_configs = []
    kv_cache_reuse, runtime_cache_reuse, _ = _run_create_py_executor(
        monkeypatch,
        sm_version=107,
        kv_cache_quant_algo=QuantAlgo.NVFP4,
        enable_chunked_prefill=enable_chunked_prefill,
        is_hybrid_linear_model=is_hybrid,
        ctx_chunk_configs=ctx_chunk_configs,
    )

    assert kv_cache_reuse is False
    assert runtime_cache_reuse is False
    # Without reuse, the hybrid model does not force snapshot chunking.
    assert ctx_chunk_configs[0] is None or ctx_chunk_configs[0][0] != (
        ContextChunkingPolicy.FORCE_CHUNK
    )


def test_mla_unsupported_sm_fallback_syncs_cache_reuse(monkeypatch):
    """Verify MLA unsupported SM fallback disables cache reuse in both config and runtime.

    When MLA is enabled but SM version (89) is unsupported, the fallback should:
    - Set kv_cache_config.enable_block_reuse to False
    - Also set model_engine.attn_runtime_features.cache_reuse to False

    This test ensures invariant synchronization is maintained across the fallback.
    """
    kv_cache_reuse, runtime_cache_reuse, _ = _run_create_py_executor(
        monkeypatch,
        sm_version=89,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
    )

    assert kv_cache_reuse is False
    assert runtime_cache_reuse is False


def test_mla_unsupported_kv_quant_fallback_syncs_cache_reuse(monkeypatch):
    """Verify MLA unsupported KV quant fallback disables cache reuse in both config and runtime.

    When MLA is enabled, SM version (90) is supported, but KV quantization (INT8) is unsupported,
    the fallback should:
    - Set kv_cache_config.enable_block_reuse to False
    - Also set model_engine.attn_runtime_features.cache_reuse to False

    This test ensures invariant synchronization is maintained across the fallback.
    """
    kv_cache_reuse, runtime_cache_reuse, _ = _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.INT8,
    )

    assert kv_cache_reuse is False
    assert runtime_cache_reuse is False


@pytest.mark.parametrize("sm_version", _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS)
def test_mla_supported_configuration_preserves_cache_reuse(monkeypatch, sm_version):
    """Verify every supported MLA SM preserves cache reuse in both config and runtime.

    When the SM version is in the MLA allowlist and KV quantization is
    NO_QUANT, no unsupported-SM fallback should occur and:
    - kv_cache_config.enable_block_reuse remains True
    - model_engine.attn_runtime_features.cache_reuse remains True
    """
    kv_cache_reuse, runtime_cache_reuse, _ = _run_create_py_executor(
        monkeypatch,
        sm_version=sm_version,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
    )

    assert kv_cache_reuse is True
    assert runtime_cache_reuse is True


def test_flashinfer_preserves_cache_reuse(monkeypatch):
    """Verify the FlashInfer backend preserves requested cache reuse."""
    kv_cache_reuse, runtime_cache_reuse, _ = _run_create_py_executor(
        monkeypatch,
        sm_version=100,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        attn_backend="FLASHINFER",
    )

    assert kv_cache_reuse is True
    assert runtime_cache_reuse is True


def test_default_transceiver_buffer_rounds_up_to_tokens_per_block(monkeypatch):
    config = CacheTransceiverConfig()

    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        cache_transceiver_config=config,
        model_max_seq_len=130,
    )

    assert config.max_tokens_in_buffer == 160


def test_default_transceiver_buffer_uses_flash_mla_block_size(monkeypatch):
    config = CacheTransceiverConfig()

    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        cache_transceiver_config=config,
        enable_flash_mla=True,
        model_max_seq_len=130,
    )

    assert config.max_tokens_in_buffer == 192


def test_explicit_transceiver_buffer_size_is_preserved(monkeypatch):
    config = CacheTransceiverConfig(max_tokens_in_buffer=256)

    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        cache_transceiver_config=config,
        enable_flash_mla=True,
        model_max_seq_len=130,
    )

    assert config.max_tokens_in_buffer == 256


def test_hybrid_force_chunk_uses_block_alignment_unit(monkeypatch):
    ctx_chunk_configs = []
    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        is_hybrid_linear_model=True,
        ctx_chunk_configs=ctx_chunk_configs,
    )

    assert ctx_chunk_configs == [(ContextChunkingPolicy.FORCE_CHUNK, 32)]


class _DeclaredRecurrentKvCacheCreator(_DummyKvCacheCreator):
    """Builds a recurrent-state manager of the kind a model declares while its model class
    declares no recurrent state."""

    estimate = False

    def try_prepare_estimation(self, encoder_profile_scope=None):
        return self.estimate

    def build_managers(self, resources, estimating_kv_cache):
        del estimating_kv_cache
        manager = object.__new__(MambaHybridCacheManagerV2)
        manager.enable_block_reuse = self._kv_cache_config.enable_block_reuse
        manager.is_draft = False
        manager._mamba_layer_mask = [True]
        manager._record_branch_snapshots = False
        manager._stream = self._execution_stream
        resources[ResourceManagerType.KV_CACHE_MANAGER] = manager

    def configure_kv_cache_capacity(self, executor):
        """Skip capacity profiling (no-op)."""

    def teardown_managers(self, resources):
        resources.pop(ResourceManagerType.KV_CACHE_MANAGER)


class _EstimatingDeclaredRecurrentKvCacheCreator(_DeclaredRecurrentKvCacheCreator):
    estimate = True


@pytest.mark.parametrize(
    "creator_cls",
    [_DeclaredRecurrentKvCacheCreator, _EstimatingDeclaredRecurrentKvCacheCreator],
    ids=["final_build", "estimation_and_final_builds"],
)
def test_declared_recurrent_manager_is_chunked_at_snapshot_points(monkeypatch, creator_cls):
    """The built manager forces the chunks, with the unit used for a declared recurrent state."""
    ctx_chunk_configs = []
    _run_create_py_executor(
        monkeypatch,
        sm_version=90,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        is_hybrid_linear_model=False,
        ctx_chunk_configs=ctx_chunk_configs,
        kv_cache_creator_cls=creator_cls,
        is_mla_model=False,
    )

    assert len(ctx_chunk_configs) >= (2 if creator_cls.estimate else 1)
    assert set(ctx_chunk_configs) == {(ContextChunkingPolicy.FORCE_CHUNK, 32)}


@pytest.mark.parametrize("sm_version", _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS)
def test_mla_supported_configuration_preserves_chunked_prefill(monkeypatch, sm_version):
    """Verify every supported MLA SM preserves chunked prefill when requested."""
    _, _, runtime_chunked_prefill = _run_create_py_executor(
        monkeypatch,
        sm_version=sm_version,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        enable_chunked_prefill=True,
    )

    assert runtime_chunked_prefill is True


def test_mla_sm121_fallback_preserves_cache_reuse_and_disables_chunked_prefill(
    monkeypatch,
):
    """Verify SM121 keeps cache reuse while disabling unsupported chunked prefill."""
    kv_cache_reuse, runtime_cache_reuse, runtime_chunked_prefill = _run_create_py_executor(
        monkeypatch,
        sm_version=121,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        enable_chunked_prefill=True,
    )

    assert kv_cache_reuse is True
    assert runtime_cache_reuse is True
    assert runtime_chunked_prefill is False


@pytest.mark.parametrize(
    "estimate, reuse_in_place, expand_ok",
    [(False, False, True), (True, False, True), (True, True, True), (True, True, False)],
    ids=["direct", "estimated_rebuild", "estimated_in_place", "estimated_in_place_declined"],
)
def test_startup_allocation_phases(monkeypatch, estimate, reuse_in_place, expand_ok):
    """Verify real creator timing across direct, rebuild, and in-place expansion allocation."""
    from tensorrt_llm._startup import _StartupTimer

    timers = []
    events = []

    class RecordingTimer(_StartupTimer):
        """Retain the real timer for assertions after executor creation."""

        def __init__(self, name):
            super().__init__(name)
            timers.append(self)

    class EstimatingCacheCreator(_DummyKvCacheCreator):
        """Drive capacity estimation without CUDA allocations."""

        def try_prepare_estimation(self, encoder_profile_scope=None):
            return estimate

        def can_reuse_kv_cache_manager_after_estimation(self, resources, final_max_seq_len):
            return reuse_in_place

        def build_managers(self, resources, estimating_kv_cache):
            events.append(("allocate", estimating_kv_cache))
            super().build_managers(resources, estimating_kv_cache)

        def configure_kv_cache_capacity(self, executor, *, preserve_kv_cache_managers=False):
            events.append(
                ("profile", executor.model_engine.warmup_purpose, preserve_kv_cache_managers)
            )

        def expand_managers(self, resources, final_max_seq_len):
            events.append(("expand", final_max_seq_len))
            return expand_ok

        def teardown_managers(self, resources):
            events.append(("teardown", None))
            resources.pop(ResourceManagerType.KV_CACHE_MANAGER)

    monkeypatch.setattr(py_executor_creator, "_StartupTimer", RecordingTimer)
    _run_create_py_executor(
        monkeypatch,
        sm_version=100,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        kv_cache_creator_cls=EstimatingCacheCreator,
    )
    assert len(timers) == 1
    phases = list(timers[0].timings)
    allocation_phases = [
        name
        for name in phases
        if name
        in {
            "profiling_kv_cache_allocation",
            "profiling_executor_creation",
            "memory_profiling_and_capacity",
            "profiling_resource_teardown",
            "final_kv_cache_allocation",
            "final_executor_creation",
        }
    ]
    if estimate and reuse_in_place:
        expected_events = [
            ("allocate", True),
            ("profile", "memory_profiling", True),
            ("expand", 128),
        ]
        if not expand_ok:
            expected_events.extend([("teardown", None), ("allocate", False)])
        assert events == expected_events
        assert allocation_phases == [
            "profiling_kv_cache_allocation",
            "profiling_executor_creation",
            "memory_profiling_and_capacity",
            "profiling_resource_teardown",
            "final_kv_cache_allocation",
            "final_executor_creation",
        ]
    elif estimate:
        assert events == [
            ("allocate", True),
            ("profile", "memory_profiling", False),
            ("teardown", None),
            ("allocate", False),
        ]
        assert allocation_phases == [
            "profiling_kv_cache_allocation",
            "profiling_executor_creation",
            "memory_profiling_and_capacity",
            "profiling_resource_teardown",
            "final_kv_cache_allocation",
            "final_executor_creation",
        ]
    else:
        assert events == [("allocate", False)]
        assert allocation_phases == ["final_kv_cache_allocation", "final_executor_creation"]
    assert phases[-1] == "executor_start_worker"
    assert timers[0].depth == 0


@pytest.mark.parametrize(
    ("offload", "mtp", "explicit_skip", "expected_skip", "expected_decode_profile"),
    [
        (False, False, False, False, False),
        (False, True, False, False, False),
        (True, False, False, True, False),
        (True, True, False, False, True),
        (True, True, True, True, False),
    ],
)
def test_decode_only_kv_cache_estimation(
    monkeypatch, offload, mtp, explicit_skip, expected_skip, expected_decode_profile
):
    llm_args = _make_llm_args()
    if mtp:
        llm_args.speculative_config = MTPDecodingConfig(max_draft_len=3)
    monkeypatch.setattr(sys.modules[__name__], "_make_llm_args", lambda: llm_args)
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", str(int(explicit_skip)))
    monkeypatch.setattr(py_executor_creator, "is_decode_only", lambda config: offload)
    modes = []

    class RecordingCacheCreator(_DummyKvCacheCreator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            modes.append((kwargs["skip_est"], kwargs["profile_sparse_decode"]))

    _run_create_py_executor(
        monkeypatch,
        sm_version=100,
        kv_cache_quant_algo=QuantAlgo.NO_QUANT,
        kv_cache_creator_cls=RecordingCacheCreator,
        cache_transceiver_config=(
            CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON")
            if offload
            else None
        ),
    )
    assert modes == [(expected_skip, expected_decode_profile)]


@pytest.mark.parametrize("failure_stage", ["profiling", "allocation", "rebind", "expand_preserved"])
def test_failed_resource_transition_closes_executor(monkeypatch, failure_stage):
    executors = []
    torn_down = []
    preserved_resources_ref = []

    class FailingCacheCreator(_DummyKvCacheCreator):
        def try_prepare_estimation(self, encoder_profile_scope=None):
            return True

        def can_reuse_kv_cache_manager_after_estimation(self, resources, final_max_seq_len):
            return failure_stage == "expand_preserved"

        def configure_kv_cache_capacity(self, executor, *, preserve_kv_cache_managers=False):
            executors.append(executor)
            if failure_stage == "profiling":
                raise RuntimeError("startup failure")
            if preserve_kv_cache_managers:
                executor.resource_manager = None
                executor._resources_released = True

        def teardown_managers(self, resources):
            torn_down.append(ResourceManagerType.KV_CACHE_MANAGER in resources)
            resources.pop(ResourceManagerType.KV_CACHE_MANAGER, None)

        def build_managers(self, resources, estimating_kv_cache):
            if not estimating_kv_cache and failure_stage == "allocation":
                raise RuntimeError("startup failure")
            super().build_managers(resources, estimating_kv_cache)
            if estimating_kv_cache:
                preserved_resources_ref.append(resources)

        def expand_managers(self, resources, final_max_seq_len):
            raise RuntimeError("startup failure")

    if failure_stage == "rebind":

        def fail_rebind(self, resources):
            raise RuntimeError("startup failure")

        monkeypatch.setattr(_DummyPyExecutor, "rebind_resources", fail_rebind)

    with pytest.raises(RuntimeError, match="startup failure"):
        _run_create_py_executor(
            monkeypatch,
            sm_version=100,
            kv_cache_quant_algo=QuantAlgo.NO_QUANT,
            kv_cache_creator_cls=FailingCacheCreator,
        )
    assert len(executors) == 1
    assert executors[0].closed
    assert not executors[0].started
    if failure_stage == "expand_preserved":
        assert torn_down == [True]
        assert ResourceManagerType.KV_CACHE_MANAGER not in preserved_resources_ref[0]
