# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.multimodal_utils import (
    bare_mm_item_scheduler,
    make_llm_request,
    make_mm_request,
)

import tensorrt_llm
import tensorrt_llm._torch.models.multimodal_encoder_data_parallel as dp_module
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    EncoderGroup,
    MultimodalEncoderContractError,
    MultimodalModelMixin,
    _build_request_multimodal_input,
    make_multimodal_encoder_model_config,
)
from tensorrt_llm._torch.models.multimodal_encoder_data_parallel import (
    EncoderDpError,
    EncoderDpStatus,
    encoder_dp_error_guard,
)
from tensorrt_llm._torch.pyexecutor.engine.multimodal import (
    MultimodalItemScheduler,
    resolve_bytes_per_mm_encoder_embedding,
    resolve_mm_encoder_output_budget,
    setup_mm_encoder_attn_metadata,
    setup_mm_encoder_cuda_graphs,
    slice_attached_embedding,
    validate_mm_encoder_scheduling_compatibility,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    MultimodalEncoderRequestError,
    initialize_multimodal_encoder_request,
    is_multimodal_encoder_ready,
    make_mm_encoder_transient_cache_key,
    release_consumed_mm_items,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemPartition,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.inputs.registry import BaseMultimodalDummyInputsBuilder, MultimodalItemMetadata
from tensorrt_llm.llmapi.llm_args import (
    MultimodalConfig,
    MultimodalEncoderCudaGraphConfig,
    MultimodalEncoderSchedulingPolicy,
)
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from types import TracebackType

# The item-scheduling surface is pure logic: no kernels, no device transfers.
pytestmark = pytest.mark.cpu_only


def test_disabled_encoder_does_not_initialize_processor() -> None:
    processor = Mock(spec=BaseMultimodalDummyInputsBuilder)
    processor.get_mm_max_tokens_per_item.side_effect = AssertionError("encoder is disabled")
    model = torch.nn.Module()
    model.mm_encoder = None
    setup_mm_encoder_attn_metadata(model, processor, 1024, None)
    processor.get_mm_max_tokens_per_item.assert_not_called()


@pytest.mark.parametrize("release_nccl_window_owners", [False, True])
def test_encoder_graph_capture_follows_metadata_setup_and_runs_once(
    release_nccl_window_owners: bool,
) -> None:
    events = []

    class Encoder(torch.nn.Module, MultimodalEncoderMixin):
        def __init__(self, name: str, config: MultimodalEncoderCudaGraphConfig | None) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(1))
            self.name = name
            self.encoder_cuda_graph_config = config
            self._blocks_graph_runner = None
            self.runner = Mock()
            self.runner.capture_all.side_effect = lambda device: events.append(
                (self.name, "capture", device)
            )

        def setup_attn_metadata(
            self,
            max_num_tokens: int,
            attention_metadata_capacity: dict[str, int] | None = None,
        ) -> None:
            events.append((self.name, "metadata", max_num_tokens))

        def _build_blocks_graph_runner(self, config: MultimodalEncoderCudaGraphConfig) -> Mock:
            assert events.index((self.name, "metadata", 1024)) >= 0
            assert config is self.encoder_cuda_graph_config
            return self.runner

    config = MultimodalEncoderCudaGraphConfig(buckets=[(256, 1)])
    model = torch.nn.Module()
    model.first = Encoder("first", config)
    model.second = Encoder("second", config)
    model.disabled = Encoder("disabled", None)
    model.shared = model.first
    model.unrelated = torch.nn.Linear(1, 1)

    setup_mm_encoder_attn_metadata(model, object(), 1024, None)
    setup_mm_encoder_cuda_graphs(model)
    setup_mm_encoder_cuda_graphs(model)

    assert events == [
        ("first", "metadata", 1024),
        ("second", "metadata", 1024),
        ("disabled", "metadata", 1024),
        ("first", "capture", torch.device("cpu")),
        ("second", "capture", torch.device("cpu")),
    ]
    assert model.first._blocks_graph_runner is model.first.runner
    assert model.second._blocks_graph_runner is model.second.runner
    model.disabled.runner.capture_all.assert_not_called()

    for encoder in (model.first, model.second, model.disabled):
        encoder.clear_blocks_cuda_graph(release_nccl_window_owners=release_nccl_window_owners)
        encoder.clear_blocks_cuda_graph(release_nccl_window_owners=release_nccl_window_owners)
        assert encoder._blocks_graph_runner is None
    for encoder in (model.first, model.second):
        encoder.runner.clear.assert_called_once_with(
            release_nccl_window_owners=release_nccl_window_owners
        )
    model.disabled.runner.clear.assert_not_called()

    setup_mm_encoder_cuda_graphs(model)
    assert model.first.runner.capture_all.call_count == 2
    assert model.second.runner.capture_all.call_count == 2
    model.disabled.runner.capture_all.assert_not_called()


def test_encoder_graph_configs_are_selected_per_tower_and_validated_together() -> None:
    class Encoder(torch.nn.Module, MultimodalEncoderMixin):
        def __init__(self, modality: str, mm_config: MultimodalConfig) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.encoder_cuda_graph_modality = modality
            self.configure_encoder_cuda_graph(mm_config)
            self.runner = Mock()

        def _build_blocks_graph_runner(self, config: MultimodalEncoderCudaGraphConfig) -> Mock:
            assert config is self.encoder_cuda_graph_config
            return self.runner

    vision_config = MultimodalEncoderCudaGraphConfig(buckets=[(256, 1)])
    audio_config = MultimodalEncoderCudaGraphConfig(buckets=[(1024, 1)])
    mm_config = MultimodalConfig(
        encoder_cuda_graph={"vision": vision_config, "audio": audio_config}
    )
    model = torch.nn.Module()
    model.vision = Encoder("vision", mm_config)
    model.audio = Encoder("audio", mm_config)
    assert model.vision.encoder_cuda_graph_config is vision_config
    assert model.audio.encoder_cuda_graph_config is audio_config

    setup_mm_encoder_cuda_graphs(model, mm_config.encoder_cuda_graph)
    setup_mm_encoder_cuda_graphs(model, mm_config.encoder_cuda_graph)
    model.vision.runner.capture_all.assert_called_once_with(torch.device("cpu"))
    model.audio.runner.capture_all.assert_called_once_with(torch.device("cpu"))


def test_unsupported_encoder_graph_modality_fails_before_any_capture() -> None:
    class VisionEncoder(torch.nn.Module, MultimodalEncoderMixin):
        encoder_cuda_graph_modality = "vision"

        def enable_blocks_cuda_graph(self) -> None:
            raise AssertionError("Validation must happen before graph capture")

    model = torch.nn.Module()
    model.encoder = VisionEncoder()
    graph_configs = {"audio": MultimodalEncoderCudaGraphConfig(buckets=[(1024, 1)])}
    with pytest.raises(ValueError, match="Unsupported.*audio.*Supported.*vision"):
        setup_mm_encoder_cuda_graphs(model, graph_configs)


def test_automatic_encoder_graph_budgets_are_resolved_per_tower_without_mutating_config() -> None:
    class Encoder(torch.nn.Module, MultimodalEncoderMixin):
        def __init__(self, modality: str, mm_config: MultimodalConfig) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.encoder_cuda_graph_modality = modality
            self.configure_encoder_cuda_graph(mm_config)
            self.build_runner = Mock(return_value=Mock())

        def _build_blocks_graph_runner(self, config: MultimodalEncoderCudaGraphConfig) -> Mock:
            return self.build_runner(config)

    mm_config = MultimodalConfig(
        encoder_cuda_graph={
            "vision": {"max_batch_size": 8},
            "audio": {"max_batch_size": 4, "max_num_tokens": 512},
        }
    )
    model = torch.nn.Module()
    model.vision = Encoder("vision", mm_config)
    model.audio = Encoder("audio", mm_config)
    setup_mm_encoder_cuda_graphs(model, mm_config.encoder_cuda_graph, max_num_tokens=2048)
    setup_mm_encoder_cuda_graphs(model, mm_config.encoder_cuda_graph, max_num_tokens=2048)

    vision_config = model.vision.build_runner.call_args.args[0]
    audio_config = model.audio.build_runner.call_args.args[0]
    assert vision_config.max_batch_size == 8
    assert vision_config.max_num_tokens == 2048
    assert audio_config.max_batch_size == 4
    assert audio_config.max_num_tokens == 512
    assert mm_config.encoder_cuda_graph["vision"].max_num_tokens is None
    assert mm_config.encoder_cuda_graph["audio"].max_num_tokens == 512
    model.vision.build_runner.assert_called_once()
    model.audio.build_runner.assert_called_once()
    model.vision._blocks_graph_runner.capture_all.assert_called_once_with(torch.device("cpu"))
    model.audio._blocks_graph_runner.capture_all.assert_called_once_with(torch.device("cpu"))


def test_automatic_encoder_graphs_need_a_token_budget_before_capture() -> None:
    encoder = MultimodalEncoderMixin()
    encoder.encoder_cuda_graph_config = MultimodalEncoderCudaGraphConfig(max_batch_size=8)
    with pytest.raises(ValueError, match="from the config or engine"):
        encoder.enable_blocks_cuda_graph()


@pytest.mark.parametrize("encoder_max_num_tokens", [None, 1024])
@pytest.mark.parametrize("item_scheduling", [False, True])
def test_engine_captures_encoder_graphs_with_original_token_budget(
    monkeypatch: pytest.MonkeyPatch,
    encoder_max_num_tokens: int | None,
    item_scheduling: bool,
) -> None:
    from tensorrt_llm._torch.pyexecutor import _util, model_engine
    from tensorrt_llm._torch.pyexecutor.engine import model_setup

    class Encoder(torch.nn.Module, MultimodalEncoderMixin):
        encoder_cuda_graph_modality = "vision"

        def __init__(self, mm_config: MultimodalConfig) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.configure_encoder_cuda_graph(mm_config)
            self.setup_attn_metadata = Mock()
            self.set_attn_max_seq_len = Mock()
            self.build_runner = Mock(return_value=Mock())

        def _build_blocks_graph_runner(self, config: MultimodalEncoderCudaGraphConfig) -> Mock:
            return self.build_runner(config)

    mm_config = MultimodalConfig(encoder_cuda_graph={"vision": {"max_batch_size": 8}})
    mapping = Mapping()
    model = torch.nn.Module()
    model.encoder = Encoder(mm_config)
    model.config = SimpleNamespace(torch_dtype=torch.float32)
    model.model_config = SimpleNamespace(
        pretrained_config=model.config,
        mapping=mapping,
        sparse_attention_config=None,
        is_generation=True,
    )
    llm_args = SimpleNamespace(
        encode_only=False,
        mm_encoder_only=False,
        get_runtime_sizes=lambda: (1, 4096, 128, 4),
        encoder_max_batch_size=None,
        encoder_max_num_tokens=encoder_max_num_tokens,
        enable_in_graph_sampling=False,
        enable_return_routed_experts=False,
        multimodal_config=mm_config,
        checkpoint_format="HF",
        trust_remote_code=False,
        disable_overlap_scheduler=True,
        kv_cache_config=None,
        sleep_config=None,
        enable_layerwise_nvtx_marker=False,
        cuda_graph_config=None,
        torch_compile_config=None,
        prefill_cuda_graph_backend=None,
        prefill_capture_num_tokens=None,
        allreduce_strategy="AUTO",
        attn_backend="TRTLLM",
        sparse_attention_config=None,
    )
    for name in (
        "should_enable_adp_dummy_fixes",
        "should_enable_scheduler_aware_adp_dummy",
        "should_enable_non_overlap_adp_forward_intent",
        "should_enable_overlap_headroom",
        "resolved_kv_cache_manager_is_v2",
    ):
        monkeypatch.setattr(_util, name, Mock(return_value=False))
    monkeypatch.setattr(_util, "compute_max_num_sequences", Mock(return_value=4))
    monkeypatch.setattr(model_setup, "_configure_deep_gemm_pdl", Mock())
    monkeypatch.setattr(model_engine, "create_input_processor", Mock(return_value=object()))
    monkeypatch.setattr(
        model_engine, "resolve_mrope_position_deltas_cache", Mock(return_value=None)
    )
    monkeypatch.setattr(model_engine, "declares_recurrent_state", Mock(return_value=False))
    scheduler = (
        SimpleNamespace(
            encoder_max_num_tokens=65536,
            output_budget_bytes=1024,
            bytes_per_embedding=4,
            attention_metadata_capacity=None,
        )
        if item_scheduling
        else None
    )
    monkeypatch.setattr(
        model_engine.MultimodalItemScheduler, "maybe_create", Mock(return_value=scheduler)
    )
    engine_cls = model_engine.ModelEngine
    monkeypatch.setattr(engine_cls, "_validate_breakable_cuda_graph_compatibility", Mock())
    monkeypatch.setattr(engine_cls, "__del__", lambda self: None)
    monkeypatch.setattr(
        model_setup,
        "get_attention_backend",
        Mock(side_effect=RuntimeError("encoder graph setup complete")),
    )
    engine = engine_cls.__new__(engine_cls)
    with pytest.raises(RuntimeError, match="encoder graph setup complete"):
        engine_cls.__init__(
            engine,
            model_path="dummy",
            mapping=mapping,
            model=model,
            llm_args=llm_args,
            checkpoint_loader=Mock(),
        )

    configured_budget = encoder_max_num_tokens if encoder_max_num_tokens is not None else 4096
    assert engine.max_num_tokens == 512
    assert engine.encoder_max_num_tokens == (65536 if item_scheduling else configured_budget)
    model.encoder.set_attn_max_seq_len.assert_called_once_with(engine.encoder_max_num_tokens)
    capture_config = model.encoder.build_runner.call_args.args[0]
    assert capture_config.max_num_tokens == configured_budget
    assert mm_config.encoder_cuda_graph["vision"].max_num_tokens is None
    model.encoder.build_runner.assert_called_once()
    model.encoder._blocks_graph_runner.capture_all.assert_called_once_with(torch.device("cpu"))


@pytest.mark.parametrize(
    ("encoder_max_num_tokens", "max_num_tokens", "tower_budget", "encoder_batch_size"),
    [(None, 4096, 4096, None), (1024, 4096, 1024, 2), (None, None, 128, None)],
    ids=["configured", "encoder_budget", "resolved"],
)
def test_mm_encoder_builder_sizes_the_towers_with_the_configured_token_budget(
    monkeypatch: pytest.MonkeyPatch,
    encoder_max_num_tokens: int | None,
    max_num_tokens: int | None,
    tower_budget: int,
    encoder_batch_size: int | None,
) -> None:
    """A merged item fits a prompt shorter than its patches, so the clamped budget is too small."""
    from tensorrt_llm._torch.pyexecutor.engine import model_setup

    model = torch.nn.Module()
    model.model_config = SimpleNamespace(mm_encoder_only=True, extra_attrs={})
    loader = Mock()
    loader.load.return_value = (model, None)
    for name in ("init_process_setup", "configure_autotuner_nvmmh", "prepare_loaded_model"):
        monkeypatch.setattr(model_setup, name, Mock())
    monkeypatch.setattr(model_setup, "create_model_loader", Mock(return_value=loader))
    monkeypatch.setattr(model_setup, "resolve_max_seq_len", lambda model, max_seq_len: max_seq_len)
    monkeypatch.setattr(model_setup, "create_engine_input_processor", Mock())
    monkeypatch.setattr(
        model_setup, "compile_model", Mock(return_value=SimpleNamespace(model=model))
    )
    monkeypatch.setattr(model_setup.MultimodalEncoderRunner, "create", Mock())
    setup_graphs = Mock()
    monkeypatch.setattr(model_setup, "setup_mm_encoder_cuda_graphs", setup_graphs)
    llm_args = SimpleNamespace(
        max_num_tokens=max_num_tokens,
        encoder_max_num_tokens=encoder_max_num_tokens,
        encoder_max_batch_size=encoder_batch_size,
        get_runtime_sizes=lambda: (1, max_num_tokens, 128, 1),
        multimodal_config=None,
        cuda_graph_config=None,
        prefill_capture_num_tokens=None,
    )

    with model_setup.build_mm_encoder_runner(
        llm_args, model_path="", checkpoint_loader=Mock(), mapping=Mapping(), dist=None
    ) as built:
        assert built.max_num_tokens == 128

    assert built.model_config.extra_attrs["encoder_max_num_tokens"] == tower_budget
    assert built.model_config.extra_attrs["encoder_batch_size"] == (encoder_batch_size or 1)
    assert setup_graphs.call_args.kwargs["max_num_tokens"] == tower_budget


@pytest.mark.parametrize("enable_padding", [False, True])
@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
def test_encoder_graphs_preserve_eager_metadata_capacity(
    enable_padding: bool, automatic: bool
) -> None:
    class Encoder(torch.nn.Module, MultimodalEncoderMixin):
        def __init__(self) -> None:
            super().__init__()
            self.encoder_cuda_graph_config = (
                MultimodalEncoderCudaGraphConfig(
                    max_batch_size=8, max_num_tokens=64, enable_padding=enable_padding
                )
                if automatic
                else MultimodalEncoderCudaGraphConfig(
                    buckets=[(64, 8)], enable_padding=enable_padding
                )
            )
            self.setup_attn_metadata = Mock()
            self.set_attn_max_seq_len = Mock()

    model = torch.nn.Module()
    model.encoder = Encoder()
    capacities = {"attention": 4}
    setup_mm_encoder_attn_metadata(model, object(), 32, capacities)
    model.encoder.setup_attn_metadata.assert_called_once_with(
        max_num_tokens=32,
        attention_metadata_capacity={"attention": 4},
    )
    model.encoder.set_attn_max_seq_len.assert_called_once_with(64)
    assert capacities == {"attention": 4}


def test_encoder_graph_modality_validation_allows_delegated_encoders() -> None:
    model = torch.nn.Module()
    model.mm_encoder = None
    setup_mm_encoder_cuda_graphs(
        model, {"audio": MultimodalEncoderCudaGraphConfig(buckets=[(1024, 1)])}
    )


def _own_status(values: Sequence[int]) -> list[Sequence[int]]:
    """A one-rank status exchange: only this rank's row."""
    return [values]


def _bind_items(
    mm_item_scheduler: MultimodalItemScheduler, request: LlmRequest, *, row_bytes: int = 8
) -> None:
    state = request.py_mm_encoder_state
    for item_idx, rows in enumerate(
        request.py_multimodal_params.item_metadata.output_embedding_lengths
    ):
        cache_key = make_mm_encoder_transient_cache_key(request.request_id, item_idx)
        assert mm_item_scheduler.encoder_cache.acquire(
            cache_key, rows * row_bytes, retain_after_release=False
        )
        state.set_item_cache_key(item_idx, cache_key, ready=False)


def test_qwen3_output_budget_uses_post_merge_embedding_capacity() -> None:
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase

    processor = object.__new__(Qwen3VLInputProcessorBase)
    processor._config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
    model = SimpleNamespace(embedding_dim=16384, embedding_dtype=torch.float16)

    budget, bytes_per_embedding = resolve_mm_encoder_output_budget(processor, 65536, model)

    assert bytes_per_embedding == 32768
    assert budget == 512 * 1024**2


def test_output_row_bytes_use_config_dtype_without_embedding_weight() -> None:
    model = SimpleNamespace(
        embedding_dim=16384,
        model_config=SimpleNamespace(torch_dtype=torch.bfloat16),
    )

    assert resolve_bytes_per_mm_encoder_embedding(model) == 32768


def test_output_budget_requires_processor_embedding_capacity() -> None:
    processor = SimpleNamespace(get_max_mm_encoder_output_embeddings=lambda *_: None)

    with pytest.raises(ValueError, match="get_max_mm_encoder_output_embeddings"):
        resolve_mm_encoder_output_budget(processor, 65536, None)


def test_eager_compatibility_is_checked_only_for_item_scheduled_models() -> None:
    args = SimpleNamespace(
        multimodal_config=SimpleNamespace(
            encoder_scheduling_policy=MultimodalEncoderSchedulingPolicy.EAGER,
            encoder_side_stream_max_ahead=0,
        ),
        pipeline_parallel_size=1,
        enable_attention_dp=True,
        cache_transceiver_config=SimpleNamespace(backend="NIXL"),
    )

    validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=False)

    with pytest.raises(ValueError, match="attention DP"):
        validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=True)

    args.enable_attention_dp = False
    with pytest.raises(ValueError, match="disaggregated"):
        validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=True)


def test_side_stream_compatibility_is_checked_only_for_item_scheduled_models() -> None:
    args = SimpleNamespace(
        multimodal_config=SimpleNamespace(
            encoder_scheduling_policy=MultimodalEncoderSchedulingPolicy.DEFAULT,
            encoder_side_stream_max_ahead=1,
        ),
        pipeline_parallel_size=1,
        enable_attention_dp=False,
        cache_transceiver_config=None,
    )

    validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=False)

    with pytest.raises(ValueError, match="side-stream prefetch"):
        validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=True)


@pytest.mark.parametrize(
    ("mm_config_kwargs", "falls_back"),
    [
        ({}, True),
        ({"encoder_scheduling_policy": "DEFAULT"}, True),
        ({"encoder_scheduling_policy": "EAGER"}, False),
    ],
    ids=["unset", "explicit-default", "explicit-eager"],
)
def test_pipeline_parallel_compatibility_is_checked_only_for_item_scheduled_models(
    mm_config_kwargs: dict, falls_back: bool
) -> None:
    args = SimpleNamespace(
        multimodal_config=MultimodalConfig(**mm_config_kwargs),
        pipeline_parallel_size=2,
        disable_mm_encoder=False,
        enable_attention_dp=False,
        cache_transceiver_config=None,
    )

    validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=False)

    with pytest.raises(ValueError, match="pipeline parallelism"):
        validate_mm_encoder_scheduling_compatibility(args, item_scheduling_enabled=True)

    class _Model(MultimodalModelMixin):
        supports_mm_encoder_item_scheduling = True

    create_kwargs = dict(
        llm_args=args, model=_Model(), input_processor=None, encoder_max_num_tokens=None
    )
    if falls_back:
        # DEFAULT runs inline encode even when set (model defaults mark every field
        # set); only EAGER fails startup.
        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.multimodal.logger.warning_once"
        ) as warning_once:
            assert MultimodalItemScheduler.maybe_create(**create_kwargs) is None
        warning_once.assert_called_once()
    else:
        with pytest.raises(ValueError, match="pipeline parallelism"):
            MultimodalItemScheduler.maybe_create(**create_kwargs)


class _AttributeConfigModel(MultimodalModelMixin):
    supports_mm_encoder_data_parallel = True
    config_reads = 0

    def __init__(self, config: ModelConfig):
        self.model_config = config


class _PropertyConfigModel(_AttributeConfigModel):
    def __init__(self, config: ModelConfig):
        self._config = config

    @property
    def model_config(self) -> ModelConfig:
        self.config_reads += 1
        return self._config


@pytest.mark.parametrize("config_model_cls", [_AttributeConfigModel, _PropertyConfigModel])
@pytest.mark.parametrize(
    ("active", "attention_dp", "scheduling", "options", "error"),
    [
        (True, True, False, {}, "requires MM encoder item scheduling"),
        (
            True,
            True,
            True,
            {"encoder_scheduling_policy": "DISABLED"},
            "requires MM encoder item scheduling",
        ),
        (True, True, True, {"disable_mm_encoder": True}, "requires MM encoder item scheduling"),
        (True, True, True, {}, None),
        (False, True, True, {"encoder_scheduling_policy": "DISABLED"}, None),
        (False, False, True, {"encoder_side_stream_max_ahead": 1}, None),
        (
            True,
            False,
            False,
            {"encoder_side_stream_max_ahead": 1},
            "does not support encoder_side_stream",
        ),
        (
            True,
            False,
            True,
            {"encoder_cuda_graph": {"vision": {"buckets": [(16, 1)]}}},
            "does not support encoder_cuda_graph",
        ),
    ],
)
def test_encoder_parallelism_validates_work_on_this_worker(
    active, attention_dp, scheduling, options, error, config_model_cls
):
    class Model(config_model_cls):
        supports_mm_encoder_item_scheduling = scheduling

    options = dict(options)
    disabled = options.pop("disable_mm_encoder", not active)
    mm_config = MultimodalConfig(encoder_data_parallel_size=2, **options)
    config = ModelConfig(
        mapping=Mapping(world_size=4, tp_size=4, enable_attention_dp=attention_dp),
        disable_mm_encoder=disabled,
        multimodal_config=mm_config,
    )
    model = Model(config)
    if active:
        make_multimodal_encoder_model_config(model.model_config)
    args = SimpleNamespace(
        pipeline_parallel_size=1, disable_mm_encoder=disabled, multimodal_config=mm_config
    )
    with patch.object(MultimodalItemScheduler, "create") as create:
        kwargs = dict(llm_args=args, model=model, input_processor=None, encoder_max_num_tokens=None)
        if error:
            with pytest.raises(ValueError, match=error):
                MultimodalItemScheduler.maybe_create(**kwargs)
        else:
            args.encoder_max_num_tokens = None
            MultimodalItemScheduler.maybe_create(**kwargs)
        assert create.called == (active and not error)


@pytest.mark.parametrize("collective", [False, True])
def test_item_encoder_classifies_request_state_contract_errors(collective: bool) -> None:
    class _Model(MultimodalModelMixin):
        _exchange_encoder_status = staticmethod(_own_status)

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    mm_item_scheduler.collective = collective
    request = make_llm_request(1)
    other = make_mm_request(2, [4])
    _bind_items(mm_item_scheduler, other)
    scheduled_items = {request.request_id: [0], other.request_id: [0]}

    with pytest.raises(MultimodalEncoderRequestError, match="no longer active") as error:
        mm_item_scheduler.forward_items([other], scheduled_items)
    assert error.value.request_ids == {request.request_id}
    assert error.value.__cause__ is None

    with pytest.raises(MultimodalEncoderRequestError, match="no encoder item state") as error:
        mm_item_scheduler.forward_items([request, other], scheduled_items)
    assert error.value.request_ids == {request.request_id}
    assert not is_multimodal_encoder_ready(other)
    assert mm_item_scheduler.encoder_cache.current_bytes == 0


def test_item_encoder_classifies_output_count_contract_error() -> None:
    class _Model(MultimodalModelMixin):
        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            encoder_input = SimpleNamespace(to_device=lambda *_args, **_kwargs: None)
            return [(encoder_input, [1], "image")]

        def forward_multimodal_encoder_items(
            self, _: Sequence[tuple[MultimodalParams, Sequence[int], str]], **limits: int | None
        ) -> list[torch.Tensor]:
            return []

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    request = make_mm_request(1, [4])
    _bind_items(mm_item_scheduler, request)

    with pytest.raises(MultimodalEncoderRequestError, match="one output per item"):
        mm_item_scheduler.forward_items([request], {request.request_id: [0]})


def test_custom_builder_validates_output_before_cache_publication() -> None:
    def build(params):
        return {"pixels": torch.cat([mp.multimodal_data["image"]["pixel_values"] for mp in params])}

    tower = Mock(side_effect=lambda pixels: pixels[[0, 0, 1]])
    model = MultimodalModelMixin()
    model.mm_encoder_groups = [EncoderGroup(("image",), tower, build)]
    model.multimodal_data_device_paths = []
    model.model_config = SimpleNamespace(torch_dtype=torch.float32)
    scheduler = bare_mm_item_scheduler(model)
    scheduler.bytes_per_embedding = 4
    requests = [make_mm_request(i, [1]) for i in (1, 2)]
    for request in requests:
        image = request.py_multimodal_data["image"]
        image["pixel_values"].fill_(request.request_id)
        image["image_sizes"] = [[1, 1]]
        _bind_items(scheduler, request, row_bytes=4)
    selected = {r.request_id: [0] for r in requests}

    with pytest.raises(
        MultimodalEncoderRequestError, match="returned 3 embeddings.*expects 2"
    ) as error:
        scheduler.forward_items(requests, selected)

    assert isinstance(error.value.__cause__, MultimodalEncoderContractError)
    assert error.value.request_ids == {1, 2}
    assert scheduler.encoder_cache.current_bytes == 0
    assert all(not is_multimodal_encoder_ready(r) for r in requests)
    tower.side_effect = lambda pixels: pixels
    scheduler.forward_items(requests, selected)
    assert tower.call_count == 2
    for request in requests:
        key = request.py_mm_encoder_state.item_cache_keys[0]
        assert scheduler.encoder_cache.get(key).item() == request.request_id


def test_item_encoder_drains_replayed_host_functions_first() -> None:
    """The item path drains replayed host functions before it runs the encoder."""
    calls = []

    class _Model(MultimodalModelMixin):
        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            encoder_input = SimpleNamespace(to_device=lambda *_args, **_kwargs: None)
            return [(encoder_input, [1], "image")]

        def forward_multimodal_encoder_items(
            self, _: Sequence[tuple[MultimodalParams, Sequence[int], str]], **limits: int | None
        ) -> list[torch.Tensor]:
            calls.append("encode")
            return []

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    request = make_mm_request(1, [4])
    _bind_items(mm_item_scheduler, request)

    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.engine.multimodal.drain_captured_hostfuncs",
            side_effect=lambda: calls.append("drain"),
        ),
        # The empty output ends the forward right after the encoder call.
        pytest.raises(MultimodalEncoderRequestError, match="one output per item"),
    ):
        mm_item_scheduler.forward_items([request], {request.request_id: [0]})

    assert calls == ["drain", "encode"]


@pytest.mark.parametrize("failure_stage", ["prepare", "forward"])
@pytest.mark.parametrize("collective", [False, True])
def test_item_encoder_translates_model_contract_errors(
    failure_stage: str, collective: bool
) -> None:
    class _Model(MultimodalModelMixin):
        _exchange_encoder_status = staticmethod(_own_status)
        text_embedding_layer = torch.nn.Embedding(1, 1)

        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            if failure_stage == "prepare":
                raise MultimodalEncoderContractError("bad request metadata")
            encoder_input = SimpleNamespace(to_device=lambda *_args, **_kwargs: None)
            return [(encoder_input, [1], "image")]

        def forward_multimodal_encoder_items(
            self, _: Sequence[tuple[MultimodalParams, Sequence[int], str]], **limits: int | None
        ) -> list[torch.Tensor]:
            with encoder_dp_error_guard(_own_status) if collective else nullcontext():
                raise MultimodalEncoderContractError("bad encoder embeddings")

        _forward_multimodal_encoder_items = forward_multimodal_encoder_items

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    mm_item_scheduler.collective = collective
    request = make_mm_request(1, [4])
    _bind_items(mm_item_scheduler, request)
    # A follower of the scheduled entry keeps its reference to produce it later.
    follower = make_mm_request(2, [4])
    shared_key = request.py_mm_encoder_state.item_cache_keys[0]
    assert mm_item_scheduler.encoder_cache.acquire(shared_key, 8, retain_after_release=False)
    follower.py_mm_encoder_state.set_item_cache_key(0, shared_key, ready=False)

    expected = "bad request metadata" if failure_stage == "prepare" else "bad encoder embeddings"
    with pytest.raises(MultimodalEncoderRequestError, match=expected) as error:
        mm_item_scheduler.forward_items([request, follower], {request.request_id: [0]})

    assert error.value.request_ids == {request.request_id}


@pytest.mark.parametrize("failure_stage", ["prepare", "forward"])
@pytest.mark.parametrize("collective", [False, True])
def test_item_encoder_does_not_translate_system_errors(
    failure_stage: str, collective: bool
) -> None:
    failure = torch.cuda.OutOfMemoryError("encoder OOM")

    class _Model(MultimodalModelMixin):
        _exchange_encoder_status = staticmethod(_own_status)
        text_embedding_layer = torch.nn.Embedding(1, 1)

        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            if failure_stage == "prepare":
                raise failure
            encoder_input = SimpleNamespace(to_device=lambda *_args, **_kwargs: None)
            return [(encoder_input, [1], "image")]

        def forward_multimodal_encoder_items(
            self, _: Sequence[tuple[MultimodalParams, Sequence[int], str]], **limits: int | None
        ) -> list[torch.Tensor]:
            with encoder_dp_error_guard(_own_status) if collective else nullcontext():
                with encoder_dp_error_guard(_own_status) if collective else nullcontext():
                    raise failure

        _forward_multimodal_encoder_items = forward_multimodal_encoder_items

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    mm_item_scheduler.collective = collective
    request = make_mm_request(1, [4])
    _bind_items(mm_item_scheduler, request)

    # With a shared pass, every rank raises the same EncoderDpError; nested
    # guards do not wrap it again.
    expected = EncoderDpError if collective else torch.cuda.OutOfMemoryError
    with pytest.raises(expected) as error:
        mm_item_scheduler.forward_items([request], {request.request_id: [0]})
    assert (error.value.__cause__ if collective else error.value) is failure
    assert failure.__cause__ is None


@pytest.mark.parametrize(
    "peer_status", [EncoderDpStatus.REQUEST_ERROR, EncoderDpStatus.SYSTEM_ERROR]
)
def test_item_encoder_scopes_peer_prepare_failure(peer_status: EncoderDpStatus) -> None:
    statuses = []

    class _Model(MultimodalModelMixin):
        embedding_dtype = torch.float32
        text_embedding_layer = torch.nn.Embedding(1, 1)

        def _exchange_encoder_status(self, values):
            statuses.append(list(values))
            # The peer failed to prepare, so it has no inputs.
            return [values, [0, peer_status]]

        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            encoder_input = SimpleNamespace(to_device=lambda *_args, **_kwargs: None)
            return [(encoder_input, [1], "image")]

        _forward_multimodal_encoder_items = Mock(return_value=[torch.ones(1, 2)])

    model = _Model()
    scheduler = bare_mm_item_scheduler(model)
    scheduler.collective = True
    scheduler.bytes_per_embedding = 8
    producer = make_mm_request(1, [4])
    _bind_items(scheduler, producer)

    if peer_status == EncoderDpStatus.REQUEST_ERROR:
        # A peer's bad request stays on the peer: this rank encodes its own items.
        scheduler.forward_items([producer], {producer.request_id: [0]})
        assert is_multimodal_encoder_ready(producer)
    else:
        with pytest.raises(EncoderDpError, match=r"rank\(s\) \[1\]"):
            scheduler.forward_items([producer], {producer.request_id: [0]})
        model._forward_multimodal_encoder_items.assert_not_called()
        assert scheduler.encoder_cache.current_bytes == 0
    # One exchange carries this rank's inputs and preparation status.
    assert statuses == [[1, EncoderDpStatus.OK]]


@pytest.mark.parametrize(
    "forward_failure,expected_error,scope_failed",
    [
        ("output_count", MultimodalEncoderRequestError, False),
        ("contract", MultimodalEncoderRequestError, False),
        ("system", torch.cuda.OutOfMemoryError, True),
        ("wrapped_contract", MultimodalEncoderRequestError, False),
        ("wrapped_system", EncoderDpError, True),
        ("request", MultimodalEncoderRequestError, False),
    ],
)
def test_item_encoder_closes_window_scope_before_request_errors(
    forward_failure: str, expected_error: type, scope_failed: bool
) -> None:
    class _Model(MultimodalModelMixin):
        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            encoder_input = SimpleNamespace(to_device=lambda *_args, **_kwargs: None)
            return [(encoder_input, [1], "image")]

        def forward_multimodal_encoder_items(
            self, _: Sequence[tuple[MultimodalParams, Sequence[int], str]], **limits: int | None
        ) -> list[torch.Tensor]:
            with (
                encoder_dp_error_guard(_own_status)
                if forward_failure.startswith("wrapped_")
                else nullcontext()
            ):
                if forward_failure.endswith("contract"):
                    raise MultimodalEncoderContractError("bad encoder embeddings")
                if forward_failure.endswith("system"):
                    raise torch.cuda.OutOfMemoryError("encoder OOM")
                if forward_failure == "request":
                    raise MultimodalEncoderRequestError("bad request", request_ids={17})
            return []

    class _RecordingScope:
        exits = []

        def __init__(self, _inputs: object) -> None:
            pass

        def __enter__(self) -> _RecordingScope:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            _exc: BaseException | None,
            _tb: TracebackType | None,
        ) -> bool:
            self.exits.append(exc_type is not None)
            return False

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    request = make_mm_request(1, [4])
    _bind_items(mm_item_scheduler, request)

    with patch(
        "tensorrt_llm._torch.pyexecutor.engine.multimodal.discard_nccl_window_tensor_outputs",
        _RecordingScope,
    ):
        with pytest.raises(expected_error) as error:
            mm_item_scheduler.forward_items([request], {request.request_id: [0]})

    # Request-level failures leave the scope normally so its window leases are
    # released; anything else still fails the scope and quarantines them.
    assert _RecordingScope.exits == [scope_failed]
    if forward_failure == "request":
        assert error.value.request_ids == {17}


@pytest.mark.parametrize("invalid_output", ["rows", "width", "dtype", "rank", "type"])
def test_item_encoder_validates_all_outputs_before_commit(invalid_output: str) -> None:
    class _Model(MultimodalModelMixin):
        model_config = SimpleNamespace(torch_dtype=torch.bfloat16)
        text_embedding_layer = torch.nn.Embedding(1, 4, dtype=torch.float32)

        def prepare_multimodal_encoder_inputs(
            self, _: Sequence[tuple[MultimodalParams, int]]
        ) -> list[tuple[SimpleNamespace, list[int], str]]:
            return []

        def forward_multimodal_encoder_items(
            self, _: Sequence[tuple[MultimodalParams, Sequence[int], str]], **limits: int | None
        ) -> list[torch.Tensor | None]:
            return outputs

    outputs = [torch.ones(1, 4, dtype=torch.bfloat16) for _ in range(3)]
    outputs[1] = {
        "rows": torch.ones(2, 4, dtype=torch.bfloat16),
        "width": torch.ones(1, 3, dtype=torch.bfloat16),
        # Same byte size as bfloat16: byte accounting alone cannot catch this.
        "dtype": torch.ones(1, 4, dtype=torch.float16),
        "rank": torch.ones(4, dtype=torch.bfloat16),
        "type": None,
    }[invalid_output]
    actual = {
        "rows": "a torch.bfloat16 tensor with shape (2, 4)",
        "width": "a torch.bfloat16 tensor with shape (1, 3)",
        "dtype": "a torch.float16 tensor with shape (1, 4)",
        "rank": "a torch.bfloat16 tensor with shape (4,)",
        "type": "NoneType",
    }[invalid_output]
    scheduler = bare_mm_item_scheduler(_Model())
    scheduler.bytes_per_embedding = resolve_bytes_per_mm_encoder_embedding(scheduler.model)
    assert scheduler.bytes_per_embedding == 8
    producers = [make_mm_request(request_id, [4]) for request_id in (1, 2, 3)]
    for request in producers:
        _bind_items(scheduler, request)
    follower = make_mm_request(4, [4])
    shared_key = producers[1].py_mm_encoder_state.item_cache_keys[0]
    assert scheduler.encoder_cache.acquire(shared_key, 8, retain_after_release=False)
    follower.py_mm_encoder_state.set_item_cache_key(0, shared_key, ready=False)
    requests = [*producers, follower]
    selected = {request.request_id: [0] for request in producers}

    with pytest.raises(MultimodalEncoderRequestError, match="must produce") as error:
        scheduler.forward_items(requests, selected)

    assert str(error.value).endswith(f"got {actual}")
    assert error.value.request_ids == {2, 4}
    assert scheduler.encoder_cache.current_bytes == 0
    for request in requests:
        state = request.py_mm_encoder_state
        assert state.item_ready == [False]
        assert state.item_cache_keys[0] is not None
        assert "image" in request.py_multimodal_data

    outputs[1] = torch.ones(1, 4, dtype=torch.bfloat16)
    scheduler.forward_items(requests, selected)
    assert scheduler.encoder_cache.current_bytes == 24
    assert all(is_multimodal_encoder_ready(request) for request in requests)
    # Raw inputs stay until prefill completes, in case a released item is needed again.
    assert all("image" in request.py_multimodal_data for request in requests)


@pytest.mark.parametrize("window", [None, (0, 3), (2, 7), (6, 8), (3, 5)])
def test_item_outputs_commit_to_prompt_ordered_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
    window: tuple[int, int] | None,
) -> None:
    class _Model(MultimodalModelMixin):
        embedding_dtype = torch.float32

        def forward_multimodal_encoder_items(
            self,
            encoder_inputs: Sequence[tuple[MultimodalParams, Sequence[int], str]],
            **limits: int | None,
        ) -> list[torch.Tensor]:
            return [
                torch.full((embedding_length, 2), float(embedding_length))
                for _, embedding_lengths, _ in encoder_inputs
                for embedding_length in embedding_lengths
            ]

    monkeypatch.setattr(MultimodalParams, "to_device", lambda self, *args, **kwargs: self)
    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    mm_item_scheduler.bytes_per_embedding = 8
    # Two image-A rows, a text-only gap, then three image-B rows.
    embed_mask_cumsum = torch.tensor([0, 1, 2, 2, 2, 3, 4, 5])
    request = make_llm_request(
        1,
        multimodal_data={
            "image": {
                "pixel_values": torch.arange(5).unsqueeze(1),
                "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 3]]),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", 0), ("image", 1)],
                encoder_token_lengths=[2, 3],
                output_embedding_lengths=[2, 3],
            ),
            "multimodal_embed_mask_cumsum": embed_mask_cumsum,
        },
        input_tokens=list(range(8)),
    )
    initialize_multimodal_encoder_request(request, max_num_tokens=8)
    _bind_items(mm_item_scheduler, request)
    state = request.py_mm_encoder_state

    mm_item_scheduler.forward_items([request], {request.request_id: [0]})

    assert state.item_ready == [True, False]
    first = mm_item_scheduler.encoder_cache.get(state.item_cache_keys[0])
    torch.testing.assert_close(first, torch.full((2, 2), 2.0))
    assert "image" in request.py_multimodal_data

    mm_item_scheduler.forward_items([request], {request.request_id: [1]})

    second = mm_item_scheduler.encoder_cache.get(state.item_cache_keys[1])
    torch.testing.assert_close(second, torch.full((3, 2), 3.0))
    assert "multimodal_embedding" not in request.py_multimodal_data
    assert "image" in request.py_multimodal_data
    assert is_multimodal_encoder_ready(request)

    runtime = None
    if window is not None:
        runtime = MultimodalRuntimeData(
            embed_mask_cumsum=embed_mask_cumsum,
            past_seen_token_num=window[0],
            chunk_end_pos=window[1],
        )
        # Progress past image A releases it; later chunks read only image B.
        request.context_current_position = window[0]
        release_consumed_mm_items(request, mm_item_scheduler.encoder_cache)
    start = runtime.num_cached_mm_tokens if runtime is not None else 0
    end = start + runtime.num_mm_tokens_in_chunk if runtime is not None else 5
    expected = torch.cat([first, second])[start:end]
    with patch("torch.cat", wraps=torch.cat) as join:
        multimodal_data = mm_item_scheduler.build_multimodal_data_for_llm(request, runtime)
    output = multimodal_data["multimodal_embedding"]
    # A chunk without image rows gets an empty embedding on the default device.
    torch.testing.assert_close(output, expected, check_device=False)
    assert join.call_count == int(start < 2 < end)
    if start < end and join.call_count == 0:
        source = first if end <= 2 else second
        assert output.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    assert multimodal_data["multimodal_embedding_is_chunk"]
    assert "multimodal_embedding_is_chunk" not in request.py_multimodal_data
    assert "multimodal_embedding" not in request.py_multimodal_data
    assert mm_item_scheduler.encoder_cache.current_bytes == (24 if start >= 2 else 40)


def test_admission_requires_item_rows_to_fill_prompt_embedding_slots() -> None:
    def make_request(embed_mask_cumsum: list[int]) -> LlmRequest:
        return make_llm_request(
            1,
            multimodal_data={
                "image": {"pixel_values": torch.empty(5, 1)},
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    item_refs=[("image", 0), ("image", 1)],
                    encoder_token_lengths=[2, 3],
                    output_embedding_lengths=[2, 3],
                ),
                "multimodal_embed_mask_cumsum": torch.tensor(embed_mask_cumsum),
            },
        )

    # Two image-A slots, a text-only gap, then three image-B slots.
    initialize_multimodal_encoder_request(make_request([0, 1, 2, 2, 2, 3, 4, 5]), max_num_tokens=8)
    for embed_mask_cumsum in ([0, 1, 2, 2, 2, 3, 4], [0, 1, 2, 2, 2, 3, 4, 5, 6]):
        with pytest.raises(ValueError, match="declare 5 embedding rows"):
            initialize_multimodal_encoder_request(make_request(embed_mask_cumsum), max_num_tokens=8)


def test_cache_hit_only_request_omits_raw_inputs_from_llm_payload() -> None:
    class _Model(MultimodalModelMixin):
        embedding_dtype = torch.float32

    mm_item_scheduler = bare_mm_item_scheduler(_Model())
    mm_item_scheduler.bytes_per_embedding = 8
    request = make_llm_request(
        1,
        multimodal_data={
            "image": {
                "pixel_values": torch.arange(2).unsqueeze(1),
                "image_grid_thw": torch.tensor([[1, 1, 2]]),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", 0)],
                encoder_token_lengths=[2],
                output_embedding_lengths=[2],
            ),
        },
    )
    initialize_multimodal_encoder_request(request, max_num_tokens=8)
    # Bind the item to an already committed entry, as a scheduler cache hit
    # does, without running `forward_items`.
    encoder_cache = mm_item_scheduler.encoder_cache
    cache_key = make_mm_encoder_transient_cache_key(request.request_id, 0)
    assert encoder_cache.acquire(cache_key, 16, retain_after_release=False)
    encoder_cache.commit(cache_key, torch.ones(2, 2))
    request.py_mm_encoder_state.set_item_cache_key(0, cache_key, ready=True)
    assert is_multimodal_encoder_ready(request)

    multimodal_data = mm_item_scheduler.build_multimodal_data_for_llm(request)

    assert "image" not in multimodal_data
    torch.testing.assert_close(multimodal_data["multimodal_embedding"], torch.ones(2, 2))
    # Only the per-forward payload drops the raw inputs.
    assert "image" in request.py_multimodal_data


class _FloatModel(MultimodalModelMixin):
    embedding_dtype = torch.float32


def _attached_request(
    embedding: torch.Tensor | list[torch.Tensor], embed_mask_cumsum: list[int]
) -> LlmRequest:
    return make_llm_request(
        1,
        multimodal_data={
            "multimodal_embedding": embedding,
            "multimodal_embed_mask_cumsum": torch.tensor(embed_mask_cumsum),
        },
        input_tokens=list(range(len(embed_mask_cumsum))),
    )


@pytest.mark.parametrize("as_list", [False, True], ids=["tensor", "list"])
@pytest.mark.parametrize(
    ("window", "rows"),
    [((0, 8), (0, 5)), ((0, 3), (0, 2)), ((3, 8), (2, 5)), ((3, 5), (2, 2)), ((2, 7), (1, 4))],
    ids=["whole", "first_chunk", "reused_prefix", "text_only_chunk", "inside_both_items"],
)
def test_attached_embedding_is_sliced_to_the_forward_rows(
    as_list: bool, window: tuple[int, int], rows: tuple[int, int]
) -> None:
    mm_item_scheduler = bare_mm_item_scheduler(_FloatModel())
    mm_item_scheduler.bytes_per_embedding = 8
    attachment = torch.arange(10, dtype=torch.float16).reshape(5, 2)
    embedding = [attachment[:2], attachment[2:]] if as_list else attachment
    # Two image-A slots, a text-only gap, then three image-B slots.
    request = _attached_request(embedding, [0, 1, 2, 2, 2, 3, 4, 5])
    initialize_multimodal_encoder_request(request, max_num_tokens=8)
    runtime = MultimodalRuntimeData(
        embed_mask_cumsum=request.py_multimodal_data["multimodal_embed_mask_cumsum"],
        past_seen_token_num=window[0],
        chunk_end_pos=window[1],
    )

    multimodal_data = mm_item_scheduler.build_multimodal_data_for_llm(request, runtime)

    output = multimodal_data["multimodal_embedding"]
    # A list stays per-item views for the batch to join on the device.
    assert isinstance(output, list) is as_list
    pieces = output if as_list else [output]
    assert all(piece.dtype == torch.float32 for piece in pieces)
    # Host rows are cast straight into the pinned staging for the H2D copy.
    assert all(piece.is_pinned() is prefer_pinned() for piece in pieces if piece.numel())
    torch.testing.assert_close(torch.cat(pieces), attachment[rows[0] : rows[1]].float())
    assert multimodal_data["multimodal_embedding_is_chunk"]
    # The request keeps the whole attachment for later chunks.
    assert request.py_multimodal_data["multimodal_embedding"] is embedding
    assert "multimodal_embedding_is_chunk" not in request.py_multimodal_data


def test_encoder_output_stored_on_a_raw_request_is_not_sliced() -> None:
    """Chunked prefill stores a raw request's encoder output on it; the model's
    gather slices that itself (EVS videos recount their rows there)."""
    request = _attached_request(torch.ones(5, 2), [0, 1, 2, 2, 2, 3, 4, 5])
    request.py_multimodal_data["video"] = {"pixel_values_videos": torch.ones(1)}
    runtime = MultimodalRuntimeData(
        embed_mask_cumsum=request.py_multimodal_data["multimodal_embed_mask_cumsum"],
        past_seen_token_num=2,
        chunk_end_pos=7,
    )

    assert slice_attached_embedding(request.py_multimodal_data, runtime) is (
        request.py_multimodal_data
    )


def test_attached_items_on_different_devices_are_attached_whole() -> None:
    mm_item_scheduler = bare_mm_item_scheduler(_FloatModel())
    mm_item_scheduler.bytes_per_embedding = 8
    embedding = [torch.ones(2, 2), torch.ones(3, 2, device="meta")]
    request = _attached_request(embedding, [0, 1, 2, 2, 2, 3, 4, 5])
    initialize_multimodal_encoder_request(request, max_num_tokens=8)
    runtime = MultimodalRuntimeData(
        embed_mask_cumsum=request.py_multimodal_data["multimodal_embed_mask_cumsum"],
        past_seen_token_num=2,
        chunk_end_pos=7,
    )

    multimodal_data = mm_item_scheduler.build_multimodal_data_for_llm(request, runtime)

    assert multimodal_data is request.py_multimodal_data
    assert "multimodal_embedding_is_chunk" not in multimodal_data


class _OptOutModel(_FloatModel):
    slices_attached_embeddings = False


@pytest.mark.parametrize(
    "model, embedding", [(_OptOutModel(), torch.ones(5, 2)), (_FloatModel(), [0])]
)
def test_attachment_the_scheduler_cannot_slice_is_attached_whole(model, embedding) -> None:
    request = _attached_request(embedding, [0, 1, 2, 2, 2, 3, 4, 5])
    cumsum = request.py_multimodal_data["multimodal_embed_mask_cumsum"]
    runtime = MultimodalRuntimeData(
        embed_mask_cumsum=cumsum, past_seen_token_num=2, chunk_end_pos=7
    )
    built = bare_mm_item_scheduler(model).build_multimodal_data_for_llm(request, runtime)
    assert built is request.py_multimodal_data


def test_attached_embedding_without_row_placement_is_attached_whole() -> None:
    mm_item_scheduler = bare_mm_item_scheduler(_FloatModel())
    request = make_llm_request(1, multimodal_data={"multimodal_embedding": torch.ones(2, 2)})
    initialize_multimodal_encoder_request(request, max_num_tokens=8)

    assert mm_item_scheduler.build_multimodal_data_for_llm(request) is request.py_multimodal_data


@pytest.mark.parametrize("embed_mask_cumsum", [[0, 1, 2, 2], [0, 1, 2, 3, 4, 5, 6]])
def test_attached_embedding_rows_must_fill_prompt_embedding_slots(
    embed_mask_cumsum: list[int],
) -> None:
    request = _attached_request(torch.ones(5, 2), embed_mask_cumsum)
    with pytest.raises(ValueError, match="have 5 rows but the prompt has"):
        initialize_multimodal_encoder_request(request, max_num_tokens=8)


def test_child_sequences_share_the_attached_embedding() -> None:
    sampling_config = tensorrt_llm.bindings.SamplingConfig()
    sampling_config.num_return_sequences = 2
    attachment = [torch.ones(2, 2), torch.zeros(3, 2)]
    parent = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=[0, 1, 2],
        sampling_config=sampling_config,
        is_streaming=False,
        py_multimodal_data={
            "multimodal_embedding": attachment,
            "multimodal_embed_mask_cumsum": torch.tensor([0, 1, 2]),
        },
    )

    parent.create_child_request(2)

    child_data = parent.child_requests[0].py_multimodal_data
    assert child_data is not parent.py_multimodal_data
    assert child_data["multimodal_embedding"] is not attachment
    assert all(a is b for a, b in zip(child_data["multimodal_embedding"], attachment))
    assert (
        child_data["multimodal_embed_mask_cumsum"]
        is not parent.py_multimodal_data["multimodal_embed_mask_cumsum"]
    )


class MultimodalSetupTestCase(unittest.TestCase):
    def test_encoder_cache_isolates_identical_uuids_by_salt(self) -> None:
        model = MultimodalModelMixin()
        model.model_config = SimpleNamespace(
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=1 << 20)
        )
        scheduler = bare_mm_item_scheduler(model)
        keys = []
        for salt in ("tenant-a", "tenant-a", "tenant-b"):
            request = LlmRequest(
                request_id=len(keys),
                max_new_tokens=1,
                input_tokens=[0, 1, 2],
                sampling_config=tensorrt_llm.bindings.SamplingConfig(1),
                is_streaming=False,
                multimodal_hashes=[[1, 2, 3, 4, 5, 6, 7, 8]],
                multimodal_positions=[1],
                multimodal_lengths=[1],
                multimodal_item_run_cu_offsets=[0, 1],
                multimodal_run_positions=[1],
                multimodal_run_lengths=[1],
                multimodal_uuids=["image-0"],
                cache_salt=salt,
                py_multimodal_data={
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        [("image", 0)], output_embedding_lengths=[1]
                    )
                },
            )
            self.assertIsNone(_build_request_multimodal_input(request, cache_enabled=False))
            _build_request_multimodal_input(request, cache_enabled=True)
            full_keys = model._encoder_cache_keys(request.py_multimodal_params)
            assert full_keys is not None
            self.assertEqual(scheduler.item_cache_keys(request), full_keys)
            keys.append(full_keys[0])
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])
        # A zero budget keeps every request on its own keys, also while live.
        model.model_config.multimodal_config.encoder_cache_max_bytes = 0
        self.assertIsNone(scheduler.item_cache_keys(request))

    def test_multimodal_encoder_max_seq_len(self) -> None:
        class CapturingEncoder(torch.nn.Module, MultimodalEncoderMixin):
            def __init__(self) -> None:
                super().__init__()
                self.setup_args = None
                self.max_seq_len = None

            def setup_attn_metadata(self, max_num_tokens: int) -> None:
                self.setup_args = max_num_tokens

            def set_attn_max_seq_len(self, max_seq_len: int) -> None:
                self.max_seq_len = max_seq_len

        encoder_max_num_tokens = 16384
        processor_max_num_tokens = 65536
        cases = [
            ({"image": processor_max_num_tokens}, processor_max_num_tokens),
            ({"image": 4096}, encoder_max_num_tokens),
            ({}, encoder_max_num_tokens),
            (None, encoder_max_num_tokens),
        ]
        for max_tokens_per_item, expected_max_seq_len in cases:
            with self.subTest(max_tokens_per_item=max_tokens_per_item):
                encoder = CapturingEncoder()
                if max_tokens_per_item is None:
                    input_processor = Mock()
                else:
                    input_processor = Mock(spec=BaseMultimodalDummyInputsBuilder)
                    input_processor.get_mm_max_tokens_per_item.return_value = max_tokens_per_item

                setup_mm_encoder_attn_metadata(
                    torch.nn.Sequential(encoder), input_processor, encoder_max_num_tokens, None
                )

                self.assertEqual(encoder.setup_args, encoder_max_num_tokens)
                self.assertEqual(encoder.max_seq_len, expected_max_seq_len)


@pytest.mark.parametrize("collective", [False, True])
def test_empty_rank_participates_in_collective_encoder_step(collective):
    class _Model(MultimodalModelMixin):
        embedding_dtype = torch.float32
        text_embedding_layer = torch.nn.Embedding(1, 1)
        peer_has_inputs = 1

        def _exchange_encoder_status(self, values):
            assert values == [0, EncoderDpStatus.OK]
            return [values, [self.peer_has_inputs, EncoderDpStatus.OK]]

        _forward_multimodal_encoder_items = Mock(return_value=[])

    scopes = []

    def record_scope(inputs):
        scopes.append(inputs)
        return nullcontext()

    model = _Model()
    scheduler = bare_mm_item_scheduler(model)
    scheduler.collective = collective
    scheduler.bytes_per_embedding = 4
    scheduler.encoder_max_num_tokens, scheduler.encoder_batch_size = 64, 4
    with patch(
        "tensorrt_llm._torch.pyexecutor.engine.multimodal.discard_nccl_window_tensor_outputs",
        record_scope,
    ):
        scheduler.forward_items([], {})
    assert model._forward_multimodal_encoder_items.call_count == int(collective)
    if collective:
        # The shared pass groups the ranks' batches within one encoder step.
        assert model._forward_multimodal_encoder_items.call_args.kwargs == {
            "max_tokens": 64,
            "max_items": 4,
        }
        # This rank has no inputs, but it still runs the encoder's TP all-reduces.
        # A window scope with no CUDA tensor does nothing, so their NCCL window
        # outputs would be freed by their destructors, which aborts the process.
        # The embedding weight gives the scope a CUDA tensor.
        (scope_inputs,) = scopes
        assert any(value is model.text_embedding_layer.weight for value in scope_inputs)

        model.model_config = ModelConfig()
        model.model_config.extra_attrs.update(encoder_max_num_tokens=24, encoder_batch_size=2)
        scheduler.forward_items([], {})
        model._forward_multimodal_encoder_items.assert_called_with([], max_tokens=24, max_items=2)
    model._forward_multimodal_encoder_items.reset_mock()
    model.peer_has_inputs = 0
    scheduler.forward_items([], {})
    model._forward_multimodal_encoder_items.assert_not_called()


class _ThreadTpGroup:
    """A TP group of thread ranks. A broken barrier means a real run would hang."""

    def __init__(self, size: int) -> None:
        self.barrier = threading.Barrier(size, timeout=10)
        self.slots: list[object] = [None] * size

    def allgather(self, rank: int, value: object) -> list[object]:
        self.slots[rank] = value
        self.barrier.wait()
        gathered = list(self.slots)
        self.barrier.wait()
        return gathered

    def get(self, mapping: Mapping) -> SimpleNamespace:
        """Stands in for ``Distributed.get``."""
        return SimpleNamespace(tp_allgather=lambda obj, **_: self.allgather(mapping.tp_rank, obj))


@pytest.mark.parametrize("encoder_dp_size", [None, 2], ids=["encoder_tp", "encoder_dp"])
@pytest.mark.parametrize("config_model_cls", [_AttributeConfigModel, _PropertyConfigModel])
def test_item_encoder_transfers_only_its_assigned_pixels(
    encoder_dp_size: int | None, monkeypatch: pytest.MonkeyPatch, config_model_cls
) -> None:
    group = _ThreadTpGroup(2)
    active_rank = threading.local()

    class Model(config_model_cls):
        embedding_dim = 2
        embedding_dtype = torch.float32
        multimodal_data_device_paths = ["image.pixel_values"]

        def __init__(self, rank: int) -> None:
            self.rank = rank
            config = ModelConfig(
                mapping=Mapping(world_size=2, rank=rank, tp_size=2),
                multimodal_config=MultimodalConfig(encoder_data_parallel_size=encoder_dp_size),
            )
            super().__init__(config)
            make_multimodal_encoder_model_config(config)
            self.text_embedding = torch.nn.Embedding(1, self.embedding_dim)
            self.residuals: list[MultimodalParams] = []
            self._encoder_forward_context = self._time_encoder
            self.mm_encoder_groups = [EncoderGroup(("image",), self.encode_pixels)]
            self.batches: list[list[float]] = []

        @property
        def text_embedding_layer(self) -> torch.nn.Embedding:
            return self.text_embedding

        def _exchange_encoder_status(self, values: Sequence[int]) -> list[list[int]]:
            return cast(list[list[int]], group.allgather(self.rank, list(values)))

        def _allgather_encoder_dp_output(
            self, tensor: torch.Tensor, row_counts: list[int]
        ) -> torch.Tensor:
            outputs = cast(list[torch.Tensor], group.allgather(self.rank, tensor))
            assert [output.shape[0] for output in outputs] == row_counts
            return torch.cat(outputs)

        def build_multimodal_encoder_input(
            self,
            param: MultimodalParams,
            local_item_indices: Sequence[int],
            modality: str | None = None,
        ) -> MultimodalParams:
            residual = super().build_multimodal_encoder_input(param, local_item_indices, modality)
            self.residuals.append(residual)
            return residual

        def encode_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
            assert active_rank.inside_encoder
            self.batches.append(pixel_values[:, 0].tolist())
            return pixel_values[:, :2]

        @contextmanager
        def _time_encoder(self) -> Iterator[None]:
            assert not active_rank.inside_encoder
            active_rank.inside_encoder = True
            try:
                yield
            finally:
                active_rank.inside_encoder = False

    transferred = [[], []]

    def record_transfer(
        param: MultimodalParams, tensor: torch.Tensor, operation: str, **kwargs: object
    ) -> torch.Tensor:
        assert operation == "to_device" and kwargs["device"] == "cuda"
        assert tensor.device.type == "cpu" and not active_rank.inside_encoder
        transferred[active_rank.rank].append((param, tensor.nbytes, tensor[:, 0].tolist()))
        return tensor

    monkeypatch.setattr(MultimodalParams, "_apply_tensor_operation", record_transfer)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.engine.multimodal.prefer_pinned", lambda: False
    )

    processor = Mock(spec=BaseMultimodalDummyInputsBuilder)
    processor.get_mm_max_tokens_per_item.return_value = {"image": 8}
    processor.get_mm_encoder_attention_metadata_capacity.return_value = None
    processor.get_max_mm_encoder_output_embeddings.return_value = 4

    def run(rank: int) -> Model:
        active_rank.rank = rank
        active_rank.inside_encoder = False
        model = Model(rank)
        # Install the cache and resolve the actual layout through the scheduler factory.
        bare_mm_item_scheduler(model)
        scheduler = MultimodalItemScheduler.create(
            model=model,
            input_processor=processor,
            encoder_max_num_tokens=32,
            configured_encoder_max_num_tokens=32,
        )
        requests = []
        scheduled = {}
        for request_id, (costs, values) in enumerate([([8], [10]), ([3, 4, 4], [20, 21, 22])], 1):
            pixels = torch.tensor(values, dtype=torch.float32)[:, None].expand(-1, 6).contiguous()
            request = make_llm_request(
                request_id,
                {
                    "image": {"pixel_values": pixels},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        item_refs=[("image", i) for i in range(len(costs))],
                        encoder_token_lengths=costs,
                        output_embedding_lengths=[1] * len(costs),
                        input_partitions={"image": {"pixel_values": MultimodalItemPartition()}},
                    ),
                },
            )
            initialize_multimodal_encoder_request(request, max_num_tokens=32)
            _bind_items(scheduler, request)
            requests.append(request)
            scheduled[request_id] = list(range(len(costs)))

        params = [request.py_multimodal_params for request in requests]
        reads = model.config_reads
        with model._time_encoder():
            reference = model.encode_multimodal_inputs(params)
        encoder_reads = model.config_reads - reads
        assert model.batches == [[10, 20, 21, 22]]
        model.batches.clear()

        reads = model.config_reads
        scheduler.forward_items(requests, scheduled)
        if encoder_dp_size is None:
            # Only the grouped encoder itself reads the model config for its limits.
            assert model.config_reads - reads == encoder_reads
        expected_batch = [[10, 20], [21, 22]][rank] if encoder_dp_size == 2 else [10, 20, 21, 22]
        assert model.batches == [expected_batch]
        for request, embeddings in zip(requests, reference.split([1, 3]), strict=True):
            state = request.py_mm_encoder_state
            assert all(state.item_ready)
            expected = request.py_multimodal_data["image"]["pixel_values"][:, :2]
            outputs = torch.cat([scheduler.encoder_cache.get(key) for key in state.item_cache_keys])
            assert torch.equal(outputs, expected)
            assert torch.equal(outputs, embeddings)
        assert torch.equal(model._run_multimodal_encoder(params), reference)
        return model

    with ThreadPoolExecutor(2) as ranks:
        models = list(ranks.map(run, range(2)))

    assert [sum(nbytes for _, nbytes, _ in rank) for rank in transferred] == (
        [48, 48] if encoder_dp_size == 2 else [96, 96]
    )
    if encoder_dp_size == 2:
        assert [[values for _, _, values in rank] for rank in transferred] == [
            [[10], [20]],
            [[21, 22]],
        ]
        # Rank 0 owns the first residual in full and stages the same object.
        assert transferred[0][0][0] is models[0].residuals[0]


class _SharedEncoderTpModel(MultimodalModelMixin):
    """TP2 with attention DP: both ranks encode each owner's batch together.

    Each item produces an embedding filled with its pixel value. The encoder raises a
    request error for ``bad_value``, and preparation raises ``prepare_error``.
    """

    supports_mm_encoder_data_parallel = True
    embedding_dtype = torch.float32
    multimodal_data_device_paths: list[str] = []  # Keep the inputs on the CPU.
    text_embedding_layer = torch.nn.Embedding(1, 1)

    def __init__(self, rank: int, group: _ThreadTpGroup, **failures: object) -> None:
        self.model_config = ModelConfig(
            mapping=Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=True),
            multimodal_config=MultimodalConfig(
                encoder_data_parallel_size=1, encoder_cache_max_bytes=0
            ),
        )
        make_multimodal_encoder_model_config(self.model_config)
        self.group = group
        self.bad_value = failures.get("bad_value")
        self.prepare_error = failures.get("prepare_error")
        self.encoded_values: list[float] = []

    def _exchange_encoder_status(self, values: Sequence[int]) -> list[object]:
        return self.group.allgather(self.model_config.mapping.tp_rank, list(values))

    def prepare_multimodal_encoder_inputs(
        self, selected_items: Sequence[tuple[MultimodalParams, int]]
    ) -> list[tuple[MultimodalParams, list[int], str]]:
        if self.prepare_error is not None:
            raise self.prepare_error
        return [
            (param, [param.item_metadata.output_embedding_lengths[index]], "image")
            for param, index in selected_items
        ]

    def encode_multimodal_inputs(self, multimodal_params, **_) -> torch.Tensor:
        embeddings = []
        for param in multimodal_params:
            value = float(param.multimodal_data["image"]["pixel_values"][0, 0])
            self.encoded_values.append(value)
            if value == self.bad_value:
                raise MultimodalEncoderContractError(f"bad item {value}")
            embeddings.append(torch.full((1, 2), value))
        return torch.cat(embeddings)


@pytest.mark.parametrize("failure", ["prepare_request", "prepare_system", "encode_request"])
def test_shared_encoder_tp_fails_only_the_requests_that_failed(failure: str) -> None:
    """Rank 0's request 100 fails; rank 1's request 200 is good."""
    group = _ThreadTpGroup(2)
    rank0_failure = {
        "prepare_request": {"prepare_error": MultimodalEncoderContractError("bad request 100")},
        "prepare_system": {"prepare_error": RuntimeError("CUDA error on rank 0")},
        # Both ranks encode owner 0's batch, so both see the bad item.
        "encode_request": {"bad_value": 100.0},
    }[failure]
    models = [
        _SharedEncoderTpModel(0, group, **rank0_failure),
        _SharedEncoderTpModel(1, group, bad_value=rank0_failure.get("bad_value")),
    ]
    schedulers, requests = [], []
    for model, request_id in zip(models, (100, 200)):
        scheduler = bare_mm_item_scheduler(model)
        scheduler.collective = True
        scheduler.bytes_per_embedding = 8
        request = make_mm_request(request_id, [4])
        request.py_multimodal_params.multimodal_data["image"]["pixel_values"].fill_(request_id)
        _bind_items(scheduler, request)
        schedulers.append(scheduler)
        requests.append(request)

    outcomes: list[BaseException | None] = [None, None]

    def run(rank: int) -> None:
        try:
            request = requests[rank]
            schedulers[rank].forward_items([request], {request.request_id: [0]})
        except BaseException as error:  # noqa: BLE001 - record every outcome
            outcomes[rank] = error

    with patch.object(dp_module, "Distributed", group), ThreadPoolExecutor(2) as ranks:
        list(ranks.map(run, range(2)))

    if failure == "prepare_system":
        # Every rank raises the same error, and nothing is encoded.
        assert all(isinstance(outcome, EncoderDpError) for outcome in outcomes)
        assert str(outcomes[0]) == str(outcomes[1])
        assert outcomes[0].__cause__ is rank0_failure["prepare_error"]
        assert models[1].encoded_values == []
        assert not is_multimodal_encoder_ready(requests[1])
        return
    # Only rank 0's own producer fails. Rank 1's batch is still encoded, by
    # both ranks, and committed.
    assert isinstance(outcomes[0], MultimodalEncoderRequestError)
    assert outcomes[0].request_ids == {100}
    assert outcomes[1] is None
    expected_values = [100.0, 200.0] if failure == "encode_request" else [200.0]
    assert [model.encoded_values for model in models] == [expected_values] * 2
    assert not is_multimodal_encoder_ready(requests[0])
    assert is_multimodal_encoder_ready(requests[1])


class _MismatchedCollective(BaseException):
    """The ranks entered different collectives: a real run would hang."""


class _ModalityTpModel(MultimodalModelMixin):
    """Shared encoder TP over two thread ranks; each encoder call is one TP forward.

    The forward starts with a TP collective. ``fail_after_image`` is raised on
    this rank after its image forward, as a rank-local failure would be.
    """

    supports_mm_encoder_data_parallel = True
    embedding_dtype = torch.float32

    def __init__(
        self, rank: int, group: _ThreadTpGroup, fail_after_image=None, *, dp_size: int = 1
    ) -> None:
        world_size = len(group.slots)
        self.model_config = ModelConfig(
            mapping=Mapping(
                world_size=world_size, rank=rank, tp_size=world_size, enable_attention_dp=True
            ),
            multimodal_config=MultimodalConfig(
                encoder_data_parallel_size=dp_size, encoder_cache_max_bytes=0
            ),
        )
        make_multimodal_encoder_model_config(self.model_config)
        self.group = group
        self.fail_after_image = fail_after_image
        self.forwards: list[str] = []
        self.status_exchanges = 0

    def _exchange_encoder_status(self, values: Sequence[int]) -> list[object]:
        self.status_exchanges += 1
        rows = self.group.allgather(self.model_config.mapping.tp_rank, list(values))
        if not all(isinstance(row, list) for row in rows):
            raise _MismatchedCollective
        return rows

    def encode_multimodal_inputs(self, multimodal_params, **_) -> torch.Tensor:
        (modality,) = {
            key for key in multimodal_params[0].multimodal_data if key in ("image", "video")
        }
        peers = self.group.allgather(self.model_config.mapping.tp_rank, ("encoder TP", modality))
        if any(peer != peers[0] for peer in peers):
            raise _MismatchedCollective
        self.forwards.append(modality)
        if modality == "image" and self.fail_after_image is not None:
            raise self.fail_after_image
        return torch.cat(
            [param.multimodal_data[modality]["pixel_values"] for param in multimodal_params]
        )


class _GroupedTpModel(_ModalityTpModel):
    embedding_dim = 2
    text_embedding_layer = torch.nn.Embedding(1, 2)
    encode_multimodal_inputs = MultimodalModelMixin.encode_multimodal_inputs


def _modality_input(
    modality: str, value: float, width: int = 2
) -> list[tuple[MultimodalParams, list[int], str]]:
    data = {
        modality: {"pixel_values": torch.full((1, width), value)},
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            [(modality, 0)],
            encoder_token_lengths=[4],
            output_embedding_lengths=[1],
            input_partitions={modality: {"pixel_values": MultimodalItemPartition.batched()}},
        ),
    }
    return [(MultimodalParams(multimodal_data=data), [1], modality)]


def test_shared_encoder_tp_batches_image_and_video_from_different_owners() -> None:
    group = _ThreadTpGroup(2)
    inputs = [_modality_input("video", 100.0), _modality_input("image", 200.0)]

    def build(params: list[MultimodalParams]) -> dict[str, torch.Tensor]:
        # The tower takes images before videos, opposite to the owners' order.
        pixels = [
            param.multimodal_data[modality]["pixel_values"]
            for modality in ("image", "video")
            for param in params
            if modality in param.multimodal_data
        ]
        return {"pixels": torch.cat(pixels)}

    def run(rank: int) -> list[torch.Tensor]:
        model = _GroupedTpModel(rank, group)

        def encode(pixels: torch.Tensor) -> torch.Tensor:
            assert group.allgather(rank, pixels[:, 0].tolist()) == [[200, 100], [200, 100]]
            return pixels

        tower = Mock(side_effect=encode)
        model.mm_encoder_groups = [EncoderGroup(("image", "video"), tower, build)]
        output = model._forward_multimodal_encoder_items(inputs[rank], max_tokens=8, max_items=2)
        tower.assert_called_once()
        return output

    with patch.object(dp_module, "Distributed", group), ThreadPoolExecutor(2) as ranks:
        outputs = list(ranks.map(run, range(2)))
    torch.testing.assert_close(outputs, [[torch.full((1, 2), value)] for value in (100.0, 200.0)])


@pytest.mark.parametrize("dp_size", [1, 2], ids=["shared_tp", "hybrid_dp_tp"])
def test_shared_encoder_tp_shares_failure_before_next_image_shape(dp_size: int) -> None:
    world = _ThreadTpGroup(2 * dp_size)
    replicas = [world] if dp_size == 1 else [_ThreadTpGroup(2) for _ in range(dp_size)]
    images = _modality_input("image", 100.0)
    if dp_size == 2:
        # Equal costs place the middle image on the other replica, which has one call.
        images += _modality_input("image", 200.0)
    images += _modality_input("image", 300.0, width=3)

    def communicator(mapping: Mapping):
        group = world if mapping.tp_size == len(world.slots) else replicas[mapping.pp_rank]

        def gather(value, **_):
            return group.allgather(mapping.tp_rank, value)

        return SimpleNamespace(tp_allgather=gather, tp_allgather_int64=gather)

    def run(rank: int) -> str:
        model = _GroupedTpModel(rank, world, dp_size=dp_size)

        def encode(pixel_values: torch.Tensor) -> torch.Tensor:
            width = pixel_values.shape[1]
            peers = replicas[rank // 2].allgather(rank % 2, ("encoder TP", width))
            if any(peer != peers[0] for peer in peers):
                raise _MismatchedCollective
            if rank == 0:
                raise RuntimeError("rank 0 failed after the first image forward")
            return pixel_values

        tower = Mock(side_effect=encode)
        model.mm_encoder_groups = [EncoderGroup(("image",), tower)]
        with pytest.raises(EncoderDpError, match="Multimodal encoder failed") as error:
            model._forward_multimodal_encoder_items(
                images if rank == 0 else [], max_tokens=12, max_items=3
            )
        tower.assert_called_once()
        return str(error.value)

    with (
        patch.object(dp_module.Distributed, "get", communicator),
        ThreadPoolExecutor(2 * dp_size) as ranks,
    ):
        errors = list(ranks.map(run, range(2 * dp_size)))
    assert len(set(errors)) == 1


@pytest.mark.parametrize("failure", ["system_error", "request_error"])
def test_shared_encoder_tp_shares_failures_before_the_next_modality(failure: str) -> None:
    """Rank 0 owns an image, rank 1 a video. Both fit one group, so both ranks
    run the image forward and then the video forward. Rank 0 fails after the
    image forward. Rank 1 must not start the video forward alone."""
    group = _ThreadTpGroup(2)
    error = {
        "system_error": RuntimeError("CUDA out of memory on rank 0"),
        "request_error": MultimodalEncoderContractError("bad image on rank 0"),
    }[failure]
    models = [_ModalityTpModel(0, group, fail_after_image=error), _ModalityTpModel(1, group)]
    inputs = [_modality_input("image", 100.0), _modality_input("video", 200.0)]
    outcomes: list[object] = [None, None]

    def run(rank: int) -> None:
        try:
            outcomes[rank] = models[rank]._forward_multimodal_encoder_items(
                inputs[rank], max_tokens=8, max_items=2
            )
        except BaseException as caught:  # noqa: BLE001 - record every outcome
            outcomes[rank] = caught

    with patch.object(dp_module, "Distributed", group), ThreadPoolExecutor(2) as ranks:
        list(ranks.map(run, range(2)))

    assert not any(isinstance(outcome, _MismatchedCollective) for outcome in outcomes)
    if failure == "system_error":
        # Every rank raises the same error before the video forward.
        assert all(isinstance(outcome, EncoderDpError) for outcome in outcomes)
        assert str(outcomes[0]) == str(outcomes[1])
        assert [model.forwards for model in models] == [["image"]] * 2
        return
    # Only rank 0's request fails. The group is encoded again one owner at a
    # time, and rank 1 gets its video embeddings.
    assert outcomes[0] is error
    torch.testing.assert_close(outcomes[1], [torch.full((1, 2), 200.0)])
    assert [model.forwards for model in models] == [["image", "image", "video"]] * 2


class _UndescribableParams(MultimodalParams):
    """A batch whose item metadata cannot be read, so it cannot be sent to the other ranks."""

    def __init__(self, error: Exception) -> None:
        super().__init__(multimodal_data={"image": {"pixel_values": torch.zeros(1, 2)}})
        self.error = error

    @property
    def item_metadata(self) -> MultimodalItemMetadata:
        raise self.error


@pytest.mark.parametrize("failure", ["system_error", "request_error"])
def test_shared_encoder_tp_shares_the_batch_status_with_its_metadata(failure: str) -> None:
    """Rank 0 cannot describe its batch, and rank 1 owns a video. The status
    goes with the batch metadata, so no status exchange runs before it."""
    group = _ThreadTpGroup(2)
    error = {
        "system_error": TypeError("unreadable item metadata on rank 0"),
        "request_error": MultimodalEncoderContractError("bad request on rank 0"),
    }[failure]
    models = [_ModalityTpModel(0, group), _ModalityTpModel(1, group)]
    inputs = [[(_UndescribableParams(error), [1], "image")], _modality_input("video", 200.0)]
    outcomes: list[object] = [None, None]

    def run(rank: int) -> None:
        try:
            outcomes[rank] = models[rank]._forward_multimodal_encoder_items(
                inputs[rank], max_tokens=8, max_items=2
            )
        except BaseException as caught:  # noqa: BLE001 - record every outcome
            outcomes[rank] = caught

    with patch.object(dp_module, "Distributed", group), ThreadPoolExecutor(2) as ranks:
        list(ranks.map(run, range(2)))

    if failure == "system_error":
        # Every rank raises the same error right after the metadata gather.
        assert all(isinstance(outcome, EncoderDpError) for outcome in outcomes)
        assert str(outcomes[0]) == str(outcomes[1])
        assert outcomes[0].__cause__ is error
        assert [model.forwards for model in models] == [[], []]
        assert [model.status_exchanges for model in models] == [0, 0]
        return
    # Rank 0 sends no batch and fails only its own request after the pass.
    # Rank 1's video is encoded by both ranks, with one status exchange.
    assert outcomes[0] is error
    torch.testing.assert_close(outcomes[1], [torch.full((1, 2), 200.0)])
    assert [model.forwards for model in models] == [["video"], ["video"]]
    assert [model.status_exchanges for model in models] == [1, 1]
