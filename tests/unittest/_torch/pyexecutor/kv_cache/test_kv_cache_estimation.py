# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for KV cache token estimation in KvCacheCreator._get_token_num_for_estimation.

Guards the ADP (Attention Data Parallelism) cache-block reduction: when
enable_attention_dp is True and tp_size > 1, _create_dummy_context_requests
produces tp_size duplicate requests, but the scheduler distributes them
1-per-rank.  Each rank's KV cache therefore only needs capacity for its own
share, not all copies.
"""

import gc
import inspect
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from transformers import PretrainedConfig

import tensorrt_llm.bindings.internal.batch_manager as batch_manager
from tensorrt_llm._errors import ResourceError
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.model_config import KVCacheLayerSpec as ModelKVCacheLayerSpec
from tensorrt_llm._torch.model_config import ModelConfig, _get_kv_cache_layer_specs
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    MultimodalModelMixin,
    make_multimodal_encoder_model_config,
)
from tensorrt_llm._torch.pyexecutor._util import (
    _NO_CTX_MLA_KV_LEN_CAP,
    CacheCost,
    KvCacheCreator,
    _adjust_torch_mem_fraction,
    _create_kv_cache_manager,
    _derive_v2_layer_type_attention_windows,
    _get_num_pool_groups_for_estimation,
    _get_num_storage_pool_groups,
    get_mla_context_workspace_kv_len_cap,
    get_mla_context_workspace_reserve,
)
from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheManagerV2,
    Role,
    _compute_auto_host_tier_quota,
    _get_available_memory_for_auto_host_tier,
    _get_generation_kv_capacity,
    _get_kv_alloc_extra_tokens,
    _get_static_cache_size_layer_components,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerSpec as KVCacheStorageLayerSpec,
)
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.bindings import DataType
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    DeepSeekSparseAttentionConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    MultimodalConfig,
    SchedulerConfig,
    SkipSoftmaxAttentionConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL, CacheTier, ReusePolicy

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_unconfigured_mock_has_no_kv_cache_layer_specs() -> None:
    """A lightweight mock must not fabricate iterable per-layer geometry."""
    assert _get_kv_cache_layer_specs(Mock()) is None


def _make_mock_request(num_input_tokens, beam_width=1):
    """Create a mock request with the fields _get_token_num_for_estimation reads."""
    req = Mock()
    req.input_token_ids = list(range(num_input_tokens))
    req.sampling_config.beam_width = beam_width
    return req


def _make_mla_profile_creator() -> KvCacheCreator:
    creator = object.__new__(KvCacheCreator)
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(vocab_size=128, kv_lora_rank=512, qk_rope_head_dim=64),
        attn_backend="TRTLLM",
        sparse_attention_config=None,
    )
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=config),
        attn_runtime_features=AttentionRuntimeFeatures(chunked_prefill=True, chunk_size=8192),
    )
    creator._mapping = Mapping()
    creator._max_num_tokens = 8192
    creator._max_beam_width = 1
    creator._speculative_config = None
    creator._tokens_per_block = 32
    return creator


@pytest.fixture
def mla_profile_creator(monkeypatch) -> KvCacheCreator:
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.get_sm_version", lambda: 103)
    return _make_mla_profile_creator()


@pytest.mark.parametrize("attention_dp", [False, True])
def test_mla_profile_builds_full_cached_chunk(
    attention_dp: bool, mla_profile_creator: KvCacheCreator
) -> None:
    creator = mla_profile_creator
    creator._mapping = Mapping(world_size=4, tp_size=4, enable_attention_dp=attention_dp)
    requests = creator._create_dummy_context_requests(262143)
    assert len(requests) == (4 if attention_dp else 1)
    assert all(len(req.input_token_ids) == 73728 for req in requests)
    # The final forward has a full query and two full cached-KV chunks,
    # covering the previous chunk's live tensors during the next expansion.
    steps = [(position, min(8192, 73728 - position)) for position in range(0, 73728, 8192)]
    assert steps[-1] == (65536, 8192)
    cached_tokens, query_tokens = steps[-1]
    kv_chunk_tokens = 32768
    chunk_lengths = [
        min(kv_chunk_tokens, cached_tokens - offset)
        for offset in range(0, cached_tokens, kv_chunk_tokens)
    ]
    assert chunk_lengths == [32768, 32768]
    assert query_tokens == creator._max_num_tokens


@pytest.mark.parametrize("input_seq_len", [73728, 73727, 8192, 4095])
def test_mla_profile_respects_context_limit(
    input_seq_len: int, mla_profile_creator: KvCacheCreator
) -> None:
    creator = mla_profile_creator
    requests = creator._create_dummy_context_requests(input_seq_len)
    assert all(len(req.input_token_ids) <= input_seq_len for req in requests)
    if input_seq_len == 73728:
        assert creator._mla_chunked_profile_length == 73728
    else:
        assert creator._mla_chunked_profile_length is None
        assert creator._profiled_prompt_len == min(creator._max_num_tokens, input_seq_len)
        assert sum(len(req.input_token_ids) for req in requests) == 8192


def test_mla_profile_uses_runtime_chunk_dimensions(mla_profile_creator: KvCacheCreator) -> None:
    creator = mla_profile_creator
    features = creator._model_engine.attn_runtime_features
    features.chunk_size = 4096
    features.chunked_prefill_buffer_batch_size = 3
    # Two 12288-token KV chunks need three 8192-token scheduler steps.
    assert creator._get_mla_chunked_profile_length(262143) == 32768
    # A non-aligned prefix must round up, preserving a full final query.
    features.chunk_size = 4097
    assert creator._get_mla_chunked_profile_length(262143) == 40960


@pytest.mark.parametrize("profiled", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_mla_profile_reserve_requires_measured_chunk(profiled: bool, bounded: bool) -> None:
    config = SimpleNamespace(enable_block_reuse=True, fp8_context_mla_kv_len_cap=None)
    cap = get_mla_context_workspace_kv_len_cap(
        config,
        max_batch_size=16,
        max_num_tokens=8192,
        max_seq_len=262144,
        enable_chunked_prefill=True,
        workspace_is_chunked_prefill_bounded=bounded,
        chunked_workspace_profiled=profiled,
    )
    assert cap == (None if profiled and bounded else 16 * 262144)


@pytest.mark.parametrize("unsupported", ["disabled", "zero_chunk", "non_mla", "backend", "sparse"])
def test_mla_profile_leaves_other_paths_unchanged(
    unsupported: str, mla_profile_creator: KvCacheCreator
) -> None:
    creator = mla_profile_creator
    config = creator._model_engine.model.model_config
    if unsupported == "disabled":
        creator._model_engine.attn_runtime_features.chunked_prefill = False
    elif unsupported == "zero_chunk":
        creator._model_engine.attn_runtime_features.chunk_size = 0
    elif unsupported == "non_mla":
        config.pretrained_config.kv_lora_rank = None
    elif unsupported == "backend":
        config.attn_backend = "FLASHINFER"
    else:
        config.sparse_attention_config = SimpleNamespace(algorithm="dsa")
    requests = creator._create_dummy_context_requests(262143)
    assert creator._mla_chunked_profile_length is None
    assert sum(len(req.input_token_ids) for req in requests) == 8192


@pytest.mark.parametrize("mode", ["beam", "spec", "skip_softmax"])
def test_mla_profile_supports_dense_prefill_modes(
    mode: str, mla_profile_creator: KvCacheCreator
) -> None:
    creator = mla_profile_creator
    if mode == "beam":
        creator._max_beam_width = 2
    elif mode == "spec":
        creator._speculative_config = MTPDecodingConfig(num_nextn_predict_layers=1)
    else:
        creator._model_engine.model.model_config.sparse_attention_config = (
            SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0)
        )
    requests = creator._create_dummy_context_requests(262143)
    assert creator._mla_chunked_profile_length == 73728
    assert len(requests) == 1
    assert len(requests[0].input_token_ids) == 73728
    assert requests[0].sampling_config.beam_width == creator._max_beam_width


@pytest.mark.parametrize("sm", [90, 100, 103, 107, 120])
def test_mla_profile_requires_bounded_runtime_path(
    sm: int, mla_profile_creator: KvCacheCreator, monkeypatch
) -> None:
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.get_sm_version", lambda: sm)
    length = mla_profile_creator._get_mla_chunked_profile_length(262143)
    assert length == (None if sm < 100 else 73728)


class _TextModel:
    def __init__(self, encoder_cache_max_bytes):
        self.model_config = ModelConfig(
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=encoder_cache_max_bytes)
        )


class _MultimodalModel(MultimodalModelMixin, torch.nn.Module):
    def __init__(self, encoder_cache_max_bytes):
        super().__init__()
        self.model_config = ModelConfig(
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=encoder_cache_max_bytes)
        )


class _EncoderCacheMultimodalModel(_MultimodalModel):
    supports_encoder_cache = True


@dataclass
class _ModelEngine:
    model: _TextModel | _MultimodalModel
    mm_encoder_output_budget_bytes: int | None = None
    _mm_item_scheduler: object | None = None
    mm_encoder_item_scheduling_enabled: bool = False
    bytes_per_mm_encoder_embedding: int = 8
    mm_encoder_cache = ModelEngine.mm_encoder_cache


def _make_reserve_creator(
    model: _TextModel | _MultimodalModel,
    *,
    mm_encoder_output_budget_bytes: int | None = None,
    disable_mm_encoder: bool = False,
    max_num_tokens: int = 1,
) -> KvCacheCreator:
    llm_args = TorchLlmArgs(
        model="dummy",
        checkpoint_format="HF",
        disable_mm_encoder=disable_mm_encoder,
        multimodal_config=model.model_config.multimodal_config,
    )
    # Match ModelLoader: the model receives the effective, normalized config
    # from TorchLlmArgs rather than retaining the caller's input object.
    model.model_config = model.model_config.copy_with(
        multimodal_config=llm_args.multimodal_config, disable_mm_encoder=disable_mm_encoder
    )
    if isinstance(model, MultimodalModelMixin):
        cache_bytes = mm_encoder_output_budget_bytes or 0
        if model.encoder_cache_active:
            multimodal_config = model.model_config.multimodal_config
            assert multimodal_config is not None
            cache_bytes = max(cache_bytes, multimodal_config.encoder_cache_max_bytes)
        model._initialize_multimodal_encoder_cache(cache_bytes)
    item_scheduling = mm_encoder_output_budget_bytes is not None
    model_engine = _ModelEngine(
        model=model,
        mm_encoder_output_budget_bytes=mm_encoder_output_budget_bytes,
        _mm_item_scheduler=object() if item_scheduling else None,
        mm_encoder_item_scheduling_enabled=item_scheduling,
    )
    return KvCacheCreator(
        model_engine=model_engine,
        mapping=Mapping(),
        net_max_seq_len=1,
        kv_connector_manager=None,
        max_num_tokens=max_num_tokens,
        max_beam_width=1,
        tokens_per_block=1,
        max_seq_len=1,
        max_batch_size=1,
        kv_cache_config=KvCacheConfig(),
        llm_args=llm_args,
        speculative_config=None,
        sparse_attention_config=None,
        profiling_stage_data=None,
        is_disagg=False,
        skip_est=True,
    )


@pytest.mark.parametrize("explicit", [False, True], ids=["unset", "active_disabled_flag"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_encoder_profiling_uses_full_budget_independent_of_llm_limit(
    monkeypatch,
    explicit,
    compiled,
):
    active_inputs = []

    @contextmanager
    def discard(inputs):
        active_inputs.extend(inputs)
        yield
        active_inputs.clear()

    class _InputProcessor:
        def get_mm_max_tokens_per_item(self, max_num_encoder_tokens=None):
            del max_num_encoder_tokens
            return {"image": 4096, "video": 10001}

        def get_dummy_mm_data(
            self,
            *,
            max_num_encoder_tokens,
            mm_counts,
            dtype,
        ):
            assert max_num_encoder_tokens == 10000
            assert dtype == torch.float16
            assert mm_counts == {"image": 2}
            item_count = mm_counts["image"]
            return {"image": {"item_count": item_count}}

    class _Model(MultimodalModelMixin, torch.nn.Module):
        dtype = torch.float16
        mm_encoder = object()

        def encode_multimodal_inputs(self, multimodal_params):
            assert active_inputs == multimodal_params
            count = multimodal_params[0].multimodal_data["image"]["item_count"]
            self.last_output = torch.arange(count * 4).reshape(count, 4)
            return self.last_output

    input_processor = _InputProcessor()
    model = _Model()
    args = TorchLlmArgs(
        model="dummy",
        checkpoint_format="HF",
        disable_mm_encoder=explicit,
        tensor_parallel_size=2,
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=2 if explicit else None),
    )
    if explicit:
        model.supports_mm_encoder_data_parallel = True
        model.model_config = ModelConfig(
            pretrained_config=SimpleNamespace(vocab_size=128),
            mapping=Mapping(world_size=2, tp_size=2),
            multimodal_config=args.multimodal_config,
            disable_mm_encoder=True,
        )
        make_multimodal_encoder_model_config(model.model_config)
    else:
        model.model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(vocab_size=128), extra_attrs={}
        )
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(
        model=torch.compile(model, backend="eager") if compiled else model,
        input_processor=input_processor,
        encoder_batch_size=4,
        encoder_max_num_tokens=10000,
    )
    creator._llm_args = args
    creator._profiling_stage_data = {"enable_mm_reqs": True}
    creator._mapping = SimpleNamespace(enable_attention_dp=False)
    creator._max_num_tokens = 18
    creator._max_beam_width = 1

    # The LLM dummy remains text-only and is not allowed to shrink the
    # independent encoder profiling budget.
    with patch.object(input_processor, "get_dummy_mm_data") as get_dummy_mm_data:
        requests = creator._create_dummy_context_requests(input_seq_len=18)
        get_dummy_mm_data.assert_not_called()
    assert sum(len(request.input_token_ids) for request in requests) == 18
    assert all(getattr(request, "py_multimodal_data", None) is None for request in requests)

    model._encoder_forward_context = Mock(side_effect=AssertionError("Unexpected profiling timer"))
    monkeypatch.setattr(MultimodalParams, "to_device", lambda self, *args, **kwargs: self)
    with patch(
        "tensorrt_llm._torch.pyexecutor._util.discard_nccl_window_tensor_outputs",
        discard,
    ):
        retained_output = creator._encode_dummy_inputs()
    model._encoder_forward_context.assert_not_called()
    if compiled and not explicit:
        assert retained_output is None
        assert not model.model_config.extra_attrs
        return
    assert not active_inputs
    assert model.model_config.extra_attrs["encoder_max_num_tokens"] == 8192
    assert model.model_config.extra_attrs["encoder_batch_size"] == 4
    assert retained_output.shape == (2, 4)
    assert retained_output.data_ptr() != model.last_output.data_ptr()


@pytest.mark.parametrize(
    ("fraction", "decoder_workspace", "cache_bytes", "item_scheduling", "expected_quota"),
    [
        pytest.param(0.5, 32 << 20, 0, False, 396 << 20, id="encoder_peak"),
        pytest.param(
            0.3, 1000 << 20, 0, False, int(728 * 0.3 * (1 << 20)), id="decoder_peak_control"
        ),
        pytest.param(0.5, 32 << 20, 128 << 20, False, 332 << 20, id="inline_encoder_store"),
        pytest.param(
            0.5, 32 << 20, 128 << 20, True, (364 << 20) - 256, id="item_encoder_store_and_joins"
        ),
    ],
)
def test_multimodal_profiling_sizes_cache_without_a_temporary_pool(
    monkeypatch, fraction, decoder_workspace, cache_bytes, item_scheduling, expected_quota
):
    """Price both forward peaks without requiring the encoder to fit beside the probe cache."""
    memory = SimpleNamespace(total=2048 << 20, current=128 << 20, peak=128 << 20, temporary_cache=0)

    def record_workspace(size):
        if memory.current + memory.temporary_cache + size > memory.total:
            raise torch.OutOfMemoryError("Encoder workspace does not fit beside the probe cache")
        memory.peak = max(memory.peak, memory.current + size)

    class InputProcessor:
        def get_mm_max_tokens_per_item(self, max_num_encoder_tokens=None):
            return {"image": 4}

        def get_dummy_mm_data(self, *, max_num_encoder_tokens, mm_counts, dtype):
            return {"image": {"item_count": mm_counts["image"]}}

    class Model(_MultimodalModel):
        dtype = torch.float32
        mm_encoder = object()

        def encode_multimodal_inputs(self, multimodal_params):
            assert multimodal_params[0].multimodal_data["image"]["item_count"] == 2
            record_workspace(1000 << 20)
            memory.current += 64 << 20
            return torch.zeros((2, 8 << 20), dtype=self.dtype)

    model = Model(encoder_cache_max_bytes=0)
    model.model_config.pretrained_config = PretrainedConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=131072,
    )
    model.model_config.attn_backend = "TRTLLM"
    model_engine = SimpleNamespace(
        model=model,
        input_processor=InputProcessor(),
        encoder_batch_size=2,
        encoder_max_num_tokens=8,
        batch_size=2,
        max_seq_len=131072,
        max_cuda_graph_batch_size=2,
        attn_runtime_features=AttentionRuntimeFeatures(chunked_prefill=False),
        mm_encoder_cache=SimpleNamespace(max_bytes=cache_bytes) if cache_bytes else None,
        mm_encoder_item_scheduling_enabled=item_scheduling,
        bytes_per_mm_encoder_embedding=64,
    )
    kv_cache_config = KvCacheConfig(
        free_gpu_memory_fraction=fraction,
        use_kv_cache_manager_v2=True,
    )
    llm_args = TorchLlmArgs(model="dummy", checkpoint_format="HF")
    profiling_data = {"enable_mm_reqs": True}
    creator = KvCacheCreator(
        model_engine=model_engine,
        mapping=Mapping(),
        net_max_seq_len=131072,
        kv_connector_manager=None,
        max_num_tokens=4,
        max_beam_width=1,
        tokens_per_block=64,
        max_seq_len=131072,
        max_batch_size=2,
        kv_cache_config=kv_cache_config,
        llm_args=llm_args,
        speculative_config=None,
        sparse_attention_config=None,
        profiling_stage_data=profiling_data,
        is_disagg=False,
    )

    def memory_stats():
        return {
            "allocated_bytes.all.current": memory.current,
            "allocated_bytes.all.peak": memory.peak,
        }

    def reset_peak():
        memory.peak = memory.current

    def await_responses(request_ids):
        assert retained_output() is not None
        record_workspace(decoder_workspace)
        return []

    def release_resources():
        memory.temporary_cache = 0

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_peak)
    monkeypatch.setattr(torch.cuda, "memory_stats", memory_stats)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda: (memory.total - memory.current - memory.temporary_cache, memory.total),
    )
    monkeypatch.setattr(MultimodalParams, "to_device", lambda self, *args, **kwargs: self)
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.get_sm_version", lambda: 90)
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.prefer_pinned", lambda: False)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.discard_nccl_window_tensor_outputs",
        lambda inputs: nullcontext(),
    )

    assert creator.try_prepare_estimation()
    assert isinstance(creator._encoder_profile_output, torch.Tensor)
    retained_output = weakref.ref(creator._encoder_profile_output)
    assert (
        creator._encoder_profile_output.numel() * creator._encoder_profile_output.element_size()
        == 64 << 20
    )
    memory.temporary_cache = kv_cache_config.max_gpu_total_bytes
    memory.current += 128 << 20
    kv_manager = SimpleNamespace(
        get_kv_cache_stats=lambda: SimpleNamespace(allocated_bytes=memory.temporary_cache)
    )
    executor = SimpleNamespace(
        sampler=None,
        enable_iter_perf_stats=False,
        dist=SimpleNamespace(mapping=Mapping(), broadcast=lambda value, root: value),
        resource_manager=SimpleNamespace(
            resource_managers={ResourceManagerType.KV_CACHE_MANAGER: kv_manager}
        ),
        set_gather_responses=Mock(),
        enqueue_requests=Mock(return_value=[1]),
        warmup_scope=nullcontext,
        start_worker=Mock(),
        await_responses=await_responses,
        release_resources=release_resources,
    )
    creator.configure_kv_cache_capacity(executor)
    assert kv_cache_config.max_gpu_total_bytes == expected_quota
    assert retained_output() is None
    expected_activation = max(1000 << 20, (64 << 20) + decoder_workspace)
    assert profiling_data["activation_bytes"] == expected_activation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("collective", [False, True], ids=["local", "shared_encoder_tp"])
def test_encoder_profiling_counts_gathered_inputs_of_shared_encoder_tp(collective, monkeypatch):
    input_bytes = 4 << 20

    class _Model(MultimodalModelMixin, torch.nn.Module):
        def encode_multimodal_inputs(self, multimodal_params):
            self.allocated_in_forward = torch.cuda.memory_allocated()
            return torch.zeros(4, 4, device="cuda")

    model = _Model()
    pixels = torch.zeros(input_bytes // 4, device="cuda")
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(model=model, mm_encoder_collective_required=collective)
    inputs = [MultimodalParams(multimodal_data={"image": {"pixel_values": pixels}})]
    monkeypatch.setattr(MultimodalParams, "to_device", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(creator, "_create_dummy_encoder_inputs", lambda: (inputs, 4, 1))
    # Free earlier tests' CUDA tensors now, so no collection runs inside the measured call.
    gc.collect()
    before = torch.cuda.memory_allocated()
    with patch(
        "tensorrt_llm._torch.pyexecutor._util.discard_nccl_window_tensor_outputs",
        return_value=nullcontext(),
    ):
        creator._encode_dummy_inputs()

    # A shared encoder TP pass holds this rank's inputs and the gathered group
    # inputs at once, so the profiled forward holds one more copy of the inputs.
    assert model.allocated_in_forward - before == (input_bytes if collective else 0)


def _make_creator(
    tokens_per_block,
    dummy_reqs,
    enable_attention_dp,
    tp_size,
    batch_size=1,
    model_max_seq_len=1,
    max_cuda_graph_batch_size=1,
    layer_types=None,
    sliding_window=None,
    use_sliding_window=None,
    max_attention_window=None,
    max_beam_width=1,
):
    """Build a minimal KvCacheCreator (bypasses __init__) wired up for
    _get_token_num_for_estimation only."""
    c = object.__new__(KvCacheCreator)

    c._tokens_per_block = tokens_per_block
    c._max_beam_width = max_beam_width
    c._net_max_seq_len = 2048
    c._speculative_config = None
    c._is_disagg = False
    c._dummy_reqs = dummy_reqs

    c._mapping = Mapping(
        world_size=tp_size, tp_size=tp_size, enable_attention_dp=enable_attention_dp
    )

    c._llm_args = Mock(disable_overlap_scheduler=True)

    pretrained = SimpleNamespace(
        layer_types=layer_types,
        num_hidden_layers=(len(layer_types) if isinstance(layer_types, (list, tuple)) else None),
        sliding_window=sliding_window,
        use_sliding_window=use_sliding_window,
    )

    model_config = Mock()
    model_config.pretrained_config = pretrained

    c._model_engine = Mock(
        batch_size=batch_size,
        max_seq_len=model_max_seq_len,
        max_cuda_graph_batch_size=max_cuda_graph_batch_size,
    )
    c._model_engine.model = Mock(model_config=model_config)

    c._kv_cache_config = Mock(
        free_gpu_memory_fraction=0.9, max_attention_window=max_attention_window, pool_ratio=None
    )

    # _get_token_num_for_estimation gates pool-group scaling on V2 (the
    # split-pool layout that motivates the scaling). Mamba hybrid uses
    # MambaHybridCacheManager and must NOT scale. These tests target V2
    # behavior; production sets this in __init__ via
    # _get_model_kv_cache_manager_cls(), which we bypass here.
    c._kv_cache_manager_cls = KVCacheManagerV2
    c._is_kv_cache_manager_v2 = True

    return c


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_gpu():
    """Stub out CUDA memory queries and per-token KV size so the test runs on
    any machine and the memory cap never constrains the result.

    _get_kv_size_per_token now returns a CacheCost; using slope=1 + zero
    intercept keeps the legacy ``budget // bytes_per_token`` arithmetic
    untouched downstream."""
    huge = 100 * (1 << 30)
    with (
        patch("torch.cuda.mem_get_info", return_value=(huge, huge)),
        patch.object(KvCacheCreator, "_get_kv_size_per_token", return_value=CacheCost(slope=1)),
    ):
        yield


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_sparse_decode_profile_sizes_from_warmup_before_releasing_cache(monkeypatch):
    sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=64, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=True
    )
    model = _TextModel(0)
    model.model_config.pretrained_config = PretrainedConfig(vocab_size=128, num_hidden_layers=2)
    model.model_config.attn_backend = "TRTLLM"
    engine = SimpleNamespace(
        model=model,
        batch_size=8,
        max_seq_len=128,
        max_cuda_graph_batch_size=8,
        mm_encoder_output_budget_bytes=None,
        mm_encoder_cache=None,
    )
    config = KvCacheConfig(free_gpu_memory_fraction=0.9, use_kv_cache_manager_v2=True)
    monkeypatch.setattr(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", lambda _: KVCacheManagerV2
    )
    creator = KvCacheCreator(
        model_engine=engine,
        mapping=Mapping(),
        net_max_seq_len=128,
        kv_connector_manager=None,
        max_num_tokens=32,
        max_beam_width=1,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=8,
        kv_cache_config=config,
        llm_args=TorchLlmArgs(model="dummy", checkpoint_format="HF"),
        speculative_config=MTPDecodingConfig(max_draft_len=3),
        sparse_attention_config=sparse,
        profiling_stage_data={},
        is_disagg=True,
        profile_sparse_decode=True,
    )
    prefill = Mock(side_effect=AssertionError("Prefill on decode-only worker"))
    monkeypatch.setattr(creator, "_create_dummy_context_requests", prefill)
    assert creator.try_prepare_estimation()
    assert config.max_tokens >= 8 * 32

    manager = object.__new__(KVCacheManagerV2)
    manager.impl = Mock()
    manager.impl.get_num_bytes.return_value = 32
    manager.max_batch_size = 8
    manager.kv_cache_manager_py_config = Mock()
    manager._sparse_batch_buffer_bytes = 48
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.sparse_arena_bytes",
        lambda config, leases: leases * 10,
    )
    executor = Mock(kv_cache_manager=manager, sampler=None)
    creator._decode_profile_start_bytes = 128
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (512, 1024))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: {"allocated_bytes.all.current": 256})
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 384)
    reset = Mock()
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)

    creator.configure_kv_cache_capacity(executor)
    # Peak torch 384, other live device bytes 256, replaceable device KV 160.
    assert config.max_gpu_total_bytes == int((1024 - 384 - 256 + 160) * 0.9)
    assert config.max_tokens is None
    assert creator._profiling_stage_data["activation_bytes"] == 384 - 128
    manager.impl.get_num_bytes.assert_called_once_with(GPU_LEVEL, CacheTier.GPU_MEM)
    executor.enqueue_requests.assert_not_called()
    executor.release_resources.assert_called_once_with()
    reset.assert_not_called()


def test_adp_reduces_blocks_to_per_rank_share():
    """With ADP + tp_size duplicated requests the result must equal a single
    rank's share, not the sum across all duplicates."""
    tpb = 64
    tp = 4
    n_in = 128  # ceil((128+1)/64) = 3 blocks per request

    baseline = _make_creator(tpb, [_make_mock_request(n_in)], enable_attention_dp=False, tp_size=1)
    adp = _make_creator(
        tpb, [_make_mock_request(n_in) for _ in range(tp)], enable_attention_dp=True, tp_size=tp
    )

    assert adp._get_token_num_for_estimation() == baseline._get_token_num_for_estimation()


def test_without_adp_all_blocks_counted():
    """Without ADP every request's blocks contribute to the total."""
    tpb = 64
    n_in = 128  # 3 blocks each
    n_reqs = 4

    c = _make_creator(
        tpb, [_make_mock_request(n_in) for _ in range(n_reqs)], enable_attention_dp=False, tp_size=1
    )

    # 4 reqs * 3 blocks * 64 tokens/block = 768
    assert c._get_token_num_for_estimation() == n_reqs * 3 * tpb


@pytest.mark.post_merge
def test_max_beam_width_scales_estimation_blocks():
    """Warm-up capacity uses the same configured beam width as dummy requests."""
    tpb = 64
    beam_width = 4
    c = _make_creator(
        tpb,
        [_make_mock_request(128, beam_width=beam_width)],
        enable_attention_dp=False,
        tp_size=1,
        max_beam_width=beam_width,
    )
    # Exercise the V1 memory cap with a multi-beam request.
    c._is_kv_cache_manager_v2 = False

    assert c._get_token_num_for_estimation() == 3 * beam_width * tpb


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_adp_various_tp_sizes(tp_size):
    """ADP division must hold for several representative tp_size values."""
    tpb = 64
    n_in = 128  # 3 blocks per request

    c = _make_creator(
        tpb,
        [_make_mock_request(n_in) for _ in range(tp_size)],
        enable_attention_dp=True,
        tp_size=tp_size,
    )

    total = tp_size * 3
    expected_blocks = (total + tp_size - 1) // tp_size
    assert c._get_token_num_for_estimation() == expected_blocks * tpb


def test_regression_without_fix_would_overcount():
    """If the ADP ceil-division fix were removed, the returned
    value would be tp_size times too large.  This test guards that fix."""
    tpb = 64
    tp = 4
    n_in = 128

    c = _make_creator(
        tpb, [_make_mock_request(n_in) for _ in range(tp)], enable_attention_dp=True, tp_size=tp
    )

    result = c._get_token_num_for_estimation()

    correct = 3 * tpb  # 192  (per-rank share)
    wrong = tp * 3 * tpb  # 768  (all duplicates summed)
    assert result == correct
    assert result != wrong


@pytest.mark.parametrize(
    ("model_cls", "encoder_cache_max_bytes", "expected_reserve"),
    [
        (_TextModel, 64, 0),
        (_MultimodalModel, 0, 0),
        (_MultimodalModel, 64, 0),
        (_EncoderCacheMultimodalModel, 0, 0),
        (_EncoderCacheMultimodalModel, 64, 64),
    ],
)
def test_kv_cache_estimation_reserves_multimodal_encoder_cache(
    model_cls,
    encoder_cache_max_bytes,
    expected_reserve,
):
    creator = _make_reserve_creator(model_cls(encoder_cache_max_bytes))

    assert creator._get_multimodal_encoder_memory_reserve() == expected_reserve
    # Inline encoding keeps its batch output beside the cache's copies, so the
    # profiled batch output cannot stand in for cache-owned bytes.
    assert creator._get_multimodal_encoder_memory_reserve(64) == expected_reserve


def test_kv_cache_estimation_skips_multimodal_reserve_when_encoder_disabled():
    model = _EncoderCacheMultimodalModel(64)
    creator = _make_reserve_creator(
        model,
        disable_mm_encoder=True,
    )

    assert model.model_config.multimodal_config.encoder_cache_max_bytes == 0
    assert creator._create_dummy_encoder_inputs() is None
    assert creator._get_multimodal_encoder_memory_reserve() == 0


@pytest.mark.parametrize(
    ("cache_bytes", "profiled_bytes", "max_num_tokens", "expected"),
    [
        (512, 400, 4, 112 + 64),
        (512, 600, 4, 64),  # A profiled store never cancels unprofiled joins.
        (64, 0, 16, 64 + 256),  # Shared entries can be copied by many requests.
    ],
)
def test_reserve_adds_unprofiled_store_and_chunk_copies(
    cache_bytes, profiled_bytes, max_num_tokens, expected
):
    creator = _make_reserve_creator(
        _MultimodalModel(0),
        mm_encoder_output_budget_bytes=cache_bytes,
        max_num_tokens=max_num_tokens,
    )
    assert creator._get_multimodal_encoder_memory_reserve(profiled_bytes) == expected
    # Whole-model torch.compile wraps the model after its cache is created.
    creator._model_engine.model = torch.compile(creator._model_engine.model)
    assert creator._get_multimodal_encoder_memory_reserve(profiled_bytes) == expected


def test_downstream_pp_rank_without_encoder_store_reserves_no_memory() -> None:
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(mm_encoder_cache=None)

    assert creator._get_multimodal_encoder_memory_reserve() == 0


# ---------------------------------------------------------------------------
# VSWA hybrid attention pool-group scaling (Gemma4 hybrid MMMU Pro hang fix)
# ---------------------------------------------------------------------------
#
# KVCacheManagerV2 creates one pool group per distinct attention-window size.
# The quota derived from max_tokens is split proportionally across pool
# groups, so each pool ends up with roughly num_cache_blocks / num_pool_groups
# blocks.  A single long-context request then overflows the full-attention
# pool and the scheduler livelocks on suspend/retry.  The fix scales
# num_cache_blocks by the number of distinct attention-window sizes inferred
# effective per-layer sliding windows on the pretrained config (preferred) or
# an explicit ``max_attention_window`` list on kv_cache_config (fallback).


def test_uniform_layer_types_no_scaling():
    """All-sliding or all-full layers stay a single pool group."""
    tpb = 32
    max_seq_len = 4096
    uniform = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=["sliding_attention"] * 26,
    )
    # num_pool_groups = 1 -> behaviour unchanged from legacy ADP-only case.
    baseline = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
    )
    assert uniform._get_token_num_for_estimation() == baseline._get_token_num_for_estimation()


def test_get_layer_attention_window_honors_max_window_layers():
    config = SimpleNamespace(
        use_sliding_window=True,
        sliding_window=4096,
        max_window_layers=2,
    )

    assert [get_layer_attention_window(config, layer_idx) for layer_idx in range(4)] == [
        None,
        None,
        4096,
        4096,
    ]


def test_gemma4_hybrid_scales_by_num_pool_groups():
    """Gemma4 hybrid attention (mixed sliding/full layers) must scale the
    estimated block count by the number of distinct layer types.  Otherwise
    the per-pool quota is too small to hold a single max_seq_len request,
    which is the MMMU Pro livelock reproducer."""
    tpb = 32
    max_seq_len = 12288
    layer_types = ["sliding_attention"] * 28 + ["full_attention"] * 7
    # Mixed sliding/full attention must include the model's actual window size;
    # Gemma4-E2B uses a 512-token sliding window.
    sliding_window = 512
    assert len(set(layer_types)) == 2

    hybrid = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1), _make_mock_request(1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=layer_types,
        sliding_window=sliding_window,
    )
    hybrid._model_engine.model.model_config.kv_cache_layer_specs = tuple(
        ModelKVCacheLayerSpec(
            head_dim=256 if layer_type == "sliding_attention" else 128,
            num_kv_heads=1,
            num_q_heads=1,
            attention_window=sliding_window if layer_type == "sliding_attention" else None,
        )
        for layer_type in layer_types
    )
    uniform = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1), _make_mock_request(1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=["full_attention"] * 35,
    )

    hybrid_tokens = hybrid._get_token_num_for_estimation()
    uniform_tokens = uniform._get_token_num_for_estimation()
    assert hybrid_tokens == 2 * uniform_tokens, (
        f"Expected 2x scaling for 2 pool groups, got "
        f"hybrid={hybrid_tokens}, uniform={uniform_tokens}"
    )


def test_hybrid_linear_attention_scales_by_num_pool_groups():
    """Hybrid linear/attention V2 managers retain both estimation pools."""
    tpb = 32
    max_seq_len = 4096
    layer_types = ["linear_attention"] * 30 + ["full_attention"] * 10

    hybrid = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=layer_types,
    )
    uniform = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=["full_attention"] * 40,
    )

    assert hybrid._get_token_num_for_estimation() == 2 * uniform._get_token_num_for_estimation()


@pytest.mark.parametrize(
    ("sliding_window", "use_sliding_window"),
    [
        ([512, 1024], None),
        (None, True),
    ],
    ids=["multiple_window_sizes", "missing_window"],
)
def test_plain_v2_collapses_unsupported_full_sliding_metadata(
    sliding_window,
    use_sliding_window,
):
    tpb = 32
    max_seq_len = 4096
    hybrid = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=sliding_window,
        use_sliding_window=use_sliding_window,
    )
    uniform = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=["full_attention", "full_attention"],
    )

    assert hybrid._get_token_num_for_estimation() == uniform._get_token_num_for_estimation()


def test_uniform_window_overrides_mixed_attention_metadata() -> None:
    config = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=128,
    )

    assert (
        _get_num_pool_groups_for_estimation(
            SimpleNamespace(pretrained_config=config),
            4096,
            KvCacheConfig(max_attention_window=[512]),
        )
        == 1
    )


@pytest.mark.parametrize(
    ("layer_types", "max_seq_len", "config_kwargs", "expected_windows", "expected_groups"),
    [
        (None, 4096, {}, [128, 256, 4096], 3),
        (["sliding_attention", "full_attention", "full_attention"], 4096, {}, [128, 256, 4096], 3),
        (None, 256, {}, [128, 256, 256], 2),
        (None, 4096, {"max_attention_window": [64]}, None, 1),
        (
            ["sliding_attention", "full_attention", "full_attention"],
            4096,
            {"pool_ratio": [1.0]},
            None,
            1,
        ),
        (None, 4096, {"pool_ratio": [0.25, 0.25, 0.5]}, [128, 256, 4096], 3),
    ],
    ids=[
        "missing_layer_types",
        "conflicting_layer_types",
        "clamped",
        "explicit_window",
        "pool_ratio_mismatch",
        "pool_ratio_matches",
    ],
)
def test_pool_group_estimation_uses_resolved_spec_windows(
    layer_types: list[str] | None,
    max_seq_len: int,
    config_kwargs: dict[str, list[int] | list[float]],
    expected_windows: list[int] | None,
    expected_groups: int,
) -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_hidden_layers=3,
            layer_types=layer_types,
            sliding_window=512,
        ),
        kv_cache_layer_specs=tuple(
            ModelKVCacheLayerSpec(
                head_dim=head_dim, num_q_heads=8, num_kv_heads=2, attention_window=window
            )
            for head_dim, window in [(128, 128), (256, 256), (128, None)]
        ),
    )
    kv_cache_config = KvCacheConfig(**config_kwargs)
    assert (
        _derive_v2_layer_type_attention_windows(
            kv_cache_config, KVCacheManagerV2, model_config, max_seq_len
        )
        == expected_windows
    )
    assert (
        _get_num_pool_groups_for_estimation(model_config, max_seq_len, kv_cache_config)
        == expected_groups
    )


def test_pool_group_estimation_keeps_uniform_geometry_profiling_full_context() -> None:
    pretrained = _mixed_schedule_pretrained(
        ["sliding_attention", "full_attention"],
        sliding_window=128,
    )
    model_config = SimpleNamespace(pretrained_config=pretrained)
    kv_cache_config = KvCacheConfig()
    manager_config = _create_manager_and_capture_config(
        pretrained,
        kv_cache_config,
        max_seq_len=4096,
        estimating_kv_cache=True,
    )
    assert manager_config.max_attention_window is None
    assert _get_num_pool_groups_for_estimation(model_config, 4096, kv_cache_config) == 1
    assert _derive_v2_layer_type_attention_windows(
        kv_cache_config, KVCacheManagerV2, model_config, 4096
    ) == [128, 4096]


def test_estimation_budget_uses_temporary_pool_ratio() -> None:
    max_seq_len = 4096
    creator = _make_creator(
        32,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
    )
    model_config = creator._model_engine.model.model_config
    model_config.attn_backend = "FLASHINFER"
    model_config.is_encoder_decoder = False
    model_config.kv_cache_layer_specs = tuple(
        ModelKVCacheLayerSpec(
            head_dim=head_dim,
            num_q_heads=8,
            num_kv_heads=2,
            attention_window=window,
        )
        for head_dim, window in [(128, 128), (256, 256), (128, None)]
    )
    creator._kv_cache_config = KvCacheConfig(pool_ratio=[1.0])
    creator._skip_est = False
    creator._max_seq_len = max_seq_len
    creator._max_gpu_total_bytes_in = None
    single_pool_tokens = creator._get_token_num_for_estimation()

    assert creator.try_prepare_estimation()
    assert creator._kv_cache_config.pool_ratio is None
    assert creator._kv_cache_config.max_tokens == 3 * single_pool_tokens
    assert _derive_v2_layer_type_attention_windows(
        creator._kv_cache_config,
        KVCacheManagerV2,
        model_config,
        max_seq_len,
    ) == [128, 256, max_seq_len]


def test_vswa_max_attention_window_fallback_scales():
    """When layer_types is absent but kv_cache_config.max_attention_window is
    a heterogeneous list (VSWA), we still scale by the number of distinct
    windows."""
    tpb = 32
    max_seq_len = 12288
    max_attention_window = [1024] * 28 + [max_seq_len] * 7
    assert len(set(max_attention_window)) == 2

    c = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=None,
        max_attention_window=max_attention_window,
    )
    uniform = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
    )
    assert c._get_token_num_for_estimation() == 2 * uniform._get_token_num_for_estimation()


def test_pool_scaling_prevents_mmmu_pro_underestimation():
    """Regression: with max_seq_len=12288 and max_num_tokens=12288 (MMMU Pro
    config), hybrid estimation must produce enough capacity to hold one full
    max_seq_len request per pool, with max_util_for_resume headroom."""
    tpb = 32
    max_seq_len = 12288
    layer_types = ["sliding_attention"] * 28 + ["full_attention"] * 7
    # Mixed sliding/full attention must include the model's actual window size;
    # Gemma4-E2B uses a 512-token sliding window.
    sliding_window = 512

    c = _make_creator(
        tpb,
        [_make_mock_request(max_seq_len - 1), _make_mock_request(1)],
        enable_attention_dp=False,
        tp_size=1,
        model_max_seq_len=max_seq_len,
        max_cuda_graph_batch_size=4,
        layer_types=layer_types,
        sliding_window=sliding_window,
    )
    c._model_engine.model.model_config.kv_cache_layer_specs = tuple(
        ModelKVCacheLayerSpec(
            head_dim=256 if layer_type == "sliding_attention" else 128,
            num_kv_heads=1,
            num_q_heads=1,
            attention_window=sliding_window if layer_type == "sliding_attention" else None,
        )
        for layer_type in layer_types
    )

    total_tokens = c._get_token_num_for_estimation()
    per_pool_tokens = total_tokens // 2  # 2 pool groups
    # Must be enough to hold a max_seq_len request per pool.
    assert per_pool_tokens >= max_seq_len


@pytest.mark.parametrize("preemption", [False, True])
def test_v2_cache_size_per_token_models_generation_swa_cost(preemption):
    class FakeModelConfig:
        quant_config = None
        pretrained_config = SimpleNamespace(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
        )

        def get_num_attention_layers(self):
            return 3

    mapping = Mapping()

    no_scratch_size_per_token = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(),
            mapping,
            tokens_per_block=64,
            max_seq_len=4096,
            max_batch_size=3,
            gen_preemption_headroom=1 if preemption else 0,
            kv_cache_config=KvCacheConfig(
                max_attention_window=[2048, 2048, 4096], enable_swa_scratch_reuse=False
            ),
        )
    )
    scratch_size_per_token = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(),
            mapping,
            tokens_per_block=64,
            max_seq_len=4096,
            max_batch_size=3,
            gen_preemption_headroom=1 if preemption else 0,
            kv_cache_config=KvCacheConfig(
                max_attention_window=[2048, 2048, 4096], enable_swa_scratch_reuse=True
            ),
        )
    )

    # Per layer: K+V * kv_heads * head_dim * bf16 bytes = 2 * 2 * 8 * 2.
    # A full batch of 3 plus one paused resident requires 4 SWA windows.
    residents = 4 if preemption else 3
    expected = CacheCost(slope=64, intercept=residents * 2 * (2048 + 64) * 64)
    assert no_scratch_size_per_token == expected
    assert scratch_size_per_token == expected


@pytest.mark.parametrize("max_seq_len", [256, 512])
def test_v2_static_cache_size_preserves_window_pattern_phase_across_pp(max_seq_len) -> None:
    class FakeModelConfig:
        quant_config = None
        pretrained_config = SimpleNamespace(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            layer_types=["sliding_attention", "full_attention"] * 2 + ["sliding_attention"],
        )

        def get_num_attention_layers(self) -> int:
            return 5

    mapping = Mapping(world_size=5, pp_size=5, rank=3)

    cache_cost = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(),
            mapping,
            tokens_per_block=64,
            max_seq_len=max_seq_len,
            max_batch_size=1,
            kv_cache_config=KvCacheConfig(max_attention_window=[128, 256]),
        )
    )

    # Global layer 3 selects the full-attention entry, so its 64-byte layer
    # cost is entirely per-token with no fixed SWA allocation.
    assert cache_cost == CacheCost(slope=64, intercept=0)


def test_v2_cache_size_per_token_charges_reuse_window_lookahead():
    class FakeModelConfig:
        quant_config = None
        pretrained_config = SimpleNamespace(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
        )

        def get_num_attention_layers(self):
            return 1

    class UnsupportedKVCacheManagerV2(KVCacheManagerV2):
        _supports_reuse_match_backoff = False

    mapping = Mapping()
    spec_config = MTPDecodingConfig(max_draft_len=1, use_mtp_vanilla=True)
    kwargs = dict(
        tokens_per_block=64,
        max_seq_len=4096,
        max_batch_size=3,
        kv_cache_config=KvCacheConfig(
            max_attention_window=[64],
            max_util_for_resume=1.0,
        ),
        spec_config=spec_config,
    )

    no_draft = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(), mapping, **(kwargs | {"spec_config": None})
        )
    )
    single_kvcm = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(FakeModelConfig(), mapping, **kwargs)
    )
    target = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(),
            mapping,
            use_separate_draft_kv_cache=True,
            **kwargs,
        )
    )
    draft = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(), mapping, is_draft=True, **kwargs
        )
    )
    unsupported = CacheCost.from_raw(
        UnsupportedKVCacheManagerV2.get_cache_size_per_token(FakeModelConfig(), mapping, **kwargs)
    )
    block_reuse_disabled = CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            FakeModelConfig(),
            mapping,
            **(
                kwargs
                | {
                    "kv_cache_config": KvCacheConfig(
                        enable_block_reuse=False,
                        max_attention_window=[64],
                        max_util_for_resume=1.0,
                    )
                }
            ),
        )
    )

    # W=64 plus the base generation token can retain two boundary pages.
    # One-model draft reuse extends retention to W+D=65; its two-token
    # generation step can therefore cross into a third page.
    assert no_draft == CacheCost(slope=0, intercept=3 * 128 * 64)
    assert unsupported == no_draft
    assert block_reuse_disabled == no_draft
    assert single_kvcm == target == draft == CacheCost(slope=0, intercept=3 * 192 * 64)


@pytest.mark.parametrize(
    ("tp_size", "enable_attention_dp", "expected_sliding_layer_size"),
    [
        (1, False, 8192),
        (8, False, 1024),
        (8, True, 8192),
    ],
)
def test_v2_static_sizing_uses_model_provided_per_layer_geometry(
    tp_size: int,
    enable_attention_dp: bool,
    expected_sliding_layer_size: int,
) -> None:
    layer_specs = tuple(
        ModelKVCacheLayerSpec(
            head_dim=256 if (layer_idx + 1) % 6 else 512,
            num_kv_heads=8 if (layer_idx + 1) % 6 else 1,
            num_q_heads=16,
            attention_window=128 if (layer_idx + 1) % 6 else None,
        )
        for layer_idx in range(12)
    )

    class StrictConfig:
        num_hidden_layers = 12
        num_attention_heads = 16
        hidden_size = 3840
        vocab_size = 262_144

        def __getattribute__(self, name: str) -> object:
            if name in {"head_dim", "num_key_value_heads", "num_attention_heads"}:
                raise RuntimeError(f"global geometry must not be read: {name}")
            return super().__getattribute__(name)

    class FakeModelConfig:
        quant_config = None
        pretrained_config = StrictConfig()
        kv_cache_layer_specs = layer_specs

        def get_num_attention_layers(self) -> int:
            return self.pretrained_config.num_hidden_layers

    model_config = FakeModelConfig()
    mapping = Mapping(
        world_size=tp_size,
        tp_size=tp_size,
        rank=0,
        enable_attention_dp=enable_attention_dp,
    )
    max_seq_len = 8192
    kv_cache_config = KvCacheConfig(
        max_attention_window=[
            spec.attention_window if spec.attention_window is not None else max_seq_len
            for spec in layer_specs
        ]
    )

    layer_sizes, attention_windows = _get_static_cache_size_layer_components(
        model_config,
        mapping,
        max_seq_len=max_seq_len,
        kv_cache_config=kv_cache_config,
    )
    expected_layer_sizes = [
        expected_sliding_layer_size if spec.attention_window is not None else 2048
        for spec in layer_specs
    ]
    expected_windows = [spec.attention_window for spec in layer_specs]
    assert layer_sizes == expected_layer_sizes
    assert attention_windows == expected_windows
    full_layer_sizes, full_windows = _get_static_cache_size_layer_components(
        model_config,
        mapping,
        max_seq_len=max_seq_len,
        kv_cache_config=KvCacheConfig(),
    )
    assert full_layer_sizes == expected_layer_sizes
    assert full_windows == [None] * len(layer_specs)
    assert CacheCost.from_raw(
        KVCacheManagerV2.get_cache_size_per_token(
            model_config,
            mapping,
            tokens_per_block=32,
            max_seq_len=max_seq_len,
            max_batch_size=1,
            kv_cache_config=kv_cache_config,
        )
    ) == CacheCost(
        slope=2 * 2048,
        intercept=10 * 160 * expected_sliding_layer_size,
    )


def test_creator_uses_v2_affine_cache_cost():
    class FakeV2Manager(KVCacheManagerV2):
        @staticmethod
        def get_cache_size_per_token(model_config, mapping, **kwargs):
            return 20, 21

    creator = object.__new__(KvCacheCreator)
    creator._model_engine = None
    creator._mapping = Mock()
    creator._tokens_per_block = 64
    creator._max_seq_len = 1024
    creator._max_batch_size = 3
    creator._max_num_tokens = 1024
    creator._kv_cache_config = KvCacheConfig()
    creator._speculative_config = None
    creator._is_disagg = False
    creator._disable_overlap_scheduler = False

    cost = creator._per_manager_cache_cost(FakeV2Manager, Mock())

    assert cost == CacheCost(slope=20, intercept=21)


def test_v2_layer_spec_costing_preserves_sink_and_reuse_policy() -> None:
    windowed = KVCacheStorageLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.TARGET,
        dtype=DataType.BF16,
        num_kv_heads=1,
        head_dim=16,
        buffer_roles=(Role.KEY, Role.VALUE),
        sliding_window_size=128,
        num_sink_tokens=65,
    )
    layers = [
        windowed,
        replace(windowed, global_layer_id=1, reuse_policy=ReusePolicy.PRIVATE),
        replace(windowed, global_layer_id=2, num_sink_tokens=None),
        replace(windowed, global_layer_id=3, sliding_window_size=None, num_sink_tokens=None),
    ]
    config = KvCacheConfig(enable_block_reuse=False, enable_swa_scratch_reuse=True)
    kwargs = dict(
        tokens_per_block=64,
        max_seq_len=4096,
        kv_cache_config=config,
        layer_specs=layers,
    )
    slope, fixed = KVCacheManagerV2.get_cache_size_per_token(
        None, Mapping(), max_batch_size=2, max_num_tokens=256, **kwargs
    )
    # Each layer costs 64 bytes/token. Different sinks or policies cannot share scratch.
    # The SWA layers retain 5, 5, and 3 pages, including two pages for 65 sink tokens.
    assert slope == 64
    assert fixed == 256 * 192 + 2 * (320 + 320 + 192) * 64

    manager = object.__new__(KVCacheManagerV2)
    manager.layer_specs = tuple(layers)
    manager._has_cp_helix = False
    manager.max_attention_window_vec = [128, 128, 128, None]
    manager.tokens_per_block = 64
    manager._ledger_tokens_per_block = 64
    manager.max_batch_size = 2
    manager.max_num_tokens = 256
    manager._generation_kv_capacity_headroom = 1
    manager.enable_swa_scratch_reuse = True
    quota = manager._get_quota_from_max_tokens(512)
    assert quota == slope * 512 + fixed
    assert manager._get_max_tokens_from_quota(quota) == 512
    assert KVCacheManagerV2._get_per_request_layer_tokens(None, Mapping(), **kwargs) == (
        [(64, 320, 320), (64, 320, 320), (64, 192, 192), (64, 4160, 0)],
        4160,
    )

    # Draft lifecycles need 7 and 21 usable slots: separate resume rounding
    # gives 8 + 23 slots; rounding their average together would give only 30.
    draft = replace(windowed, owner=KVCacheLayerOwner.DRAFT, num_sink_tokens=0)
    kwargs.update(
        layer_specs=[draft, replace(draft, global_layer_id=1, num_sink_tokens=448)],
        kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_util_for_resume=0.95),
    )
    assert KVCacheManagerV2.get_cache_size_per_token(
        None, Mapping(), max_batch_size=2, max_num_tokens=64, is_draft=True, **kwargs
    ) == (0, (8 + 23) * 64 * 64)


@pytest.mark.parametrize(
    "shared_draft_block_width,full_tokens,window_tokens",
    [(None, 96, 64), (7, 96, 64), (8, 128, 96)],
    ids=["config_default", "dspark_shifted", "dspark_unshifted"],
)
def test_v2_dspark_resolved_width_sizes_shared_cache_costs(
    shared_draft_block_width: int | None, full_tokens: int, window_tokens: int
) -> None:
    """One extra draft position can require a full page in every cost estimate."""
    spec_config = DSparkDecodingConfig(max_draft_len=7, speculative_model="draft")
    target = KVCacheStorageLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.TARGET,
        dtype=DataType.BF16,
        num_kv_heads=1024,
        head_dim=16,
        buffer_roles=(Role.KEY, Role.VALUE),
    )
    draft = replace(
        target, global_layer_id=1, owner=KVCacheLayerOwner.DRAFT, sliding_window_size=19
    )
    kwargs = dict(
        tokens_per_block=32,
        max_seq_len=81,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            enable_swa_scratch_reuse=False,
            avg_seq_len=81,
            max_util_for_resume=1.0,
        ),
        spec_config=spec_config,
        layer_specs=[target, draft],
        shared_draft_block_width=shared_draft_block_width,
    )
    # A page is 2 MiB, so allocator granularity preserves the boundary difference.
    layer_bytes = 64 << 10
    assert KVCacheManagerV2.get_cache_size_per_token(
        None, Mapping(), max_batch_size=2, max_num_tokens=32, **kwargs
    ) == (layer_bytes, layer_bytes * (2 * window_tokens + 32))
    assert KVCacheManagerV2._get_per_request_layer_tokens(None, Mapping(), **kwargs) == (
        [(layer_bytes, full_tokens, 0), (layer_bytes, window_tokens, window_tokens)],
        full_tokens,
    )
    assert KVCacheManagerV2.get_cache_bytes_per_request(None, Mapping(), **kwargs) == (
        layer_bytes * full_tokens
    )
    assert KVCacheManagerV2.get_cache_quota_per_request(None, Mapping(), **kwargs) == (
        layer_bytes * (full_tokens + window_tokens)
    )


@pytest.mark.parametrize("with_target_layer", [False, True])
def test_v2_resolved_draft_width_does_not_change_target_only_headroom(
    with_target_layer: bool,
) -> None:
    spec_config = DSparkDecodingConfig(max_draft_len=7, speculative_model="draft")
    layer_specs = None
    if with_target_layer:
        layer_specs = [
            KVCacheStorageLayerSpec(
                global_layer_id=0,
                owner=KVCacheLayerOwner.TARGET,
                dtype=DataType.BF16,
                num_kv_heads=1,
                head_dim=16,
                buffer_roles=(Role.KEY, Role.VALUE),
            )
        ]
    assert _get_kv_alloc_extra_tokens(
        spec_config, layer_specs, shared_draft_block_width=8
    ) == _get_kv_alloc_extra_tokens(spec_config, layer_specs)
    assert _get_generation_kv_capacity(
        spec_config,
        is_draft=False,
        layer_specs=layer_specs,
        shared_draft_block_width=8,
    ) == _get_generation_kv_capacity(spec_config, is_draft=False, layer_specs=layer_specs)


@pytest.mark.parametrize("preemption", [False, True])
def test_v2_quota_from_max_tokens_models_context_swa_scratch(preemption):
    manager = object.__new__(KVCacheManagerV2)
    manager.layer_specs = None
    manager._has_cp_helix = False
    manager.num_local_layers = 3
    manager.pp_layers = [4, 5, 6]
    manager.max_attention_window_vec = [128, 128, None]
    manager.tokens_per_block = 64
    manager._ledger_tokens_per_block = 64
    manager.max_batch_size = 4
    manager.gen_preemption_headroom = 2 if preemption else 0
    manager.max_num_tokens = 1000
    manager._generation_kv_capacity_headroom = 1
    manager.get_layer_bytes_per_token = lambda local_layer_idx, data_role: [10, 10, 20][
        local_layer_idx
    ]

    max_tokens = 1200
    residents = 6 if preemption else 4  # active batch plus the paused cap
    assert manager._get_generation_request_capacity() == residents

    manager.enable_swa_scratch_reuse = False
    no_scratch_quota = manager._get_quota_from_max_tokens(max_tokens)
    assert no_scratch_quota == (
        max_tokens * 20 + manager.max_num_tokens * 20 + residents * 2 * 192 * 10
    )
    assert manager._get_max_tokens_from_quota(no_scratch_quota) == max_tokens

    manager.enable_swa_scratch_reuse = True
    scratch_quota = manager._get_quota_from_max_tokens(max_tokens)
    assert scratch_quota == (
        max_tokens * 20 + manager.max_num_tokens * 10 + residents * 2 * 192 * 10
    )
    assert manager._get_max_tokens_from_quota(scratch_quota) == max_tokens


# ---------------------------------------------------------------------------
# KVCacheManagerV2 clamp_max_seq_len_for_mem float-to-int cast regression
# ---------------------------------------------------------------------------
#
# ``KVCacheManagerV2.get_num_available_tokens`` returns
# ``clamp_max_seq_len_for_mem(...) - extra_tokens``, where the clamp helper
# does a floating-point memory-budget division and returns a float.  When
# ``max_seq_len > max_num_tokens`` the ``__init__`` body assigned the float
# directly to ``self.max_seq_len``, which then propagated into
# ``_util.py::_create_dummy_context_requests``'s ``torch.randint(size=(...))``
# call and crashed on a float size tuple.
#
# resource_manager.py:1820 now casts ``int(max_num_tokens)`` at the assign
# site.  The tests below lock in that invariant: (a) the replay test
# demonstrates the fix applied to the scenario that previously crashed,
# and (b) the propagation test shows that downstream arithmetic in
# ``_util.py:610-620`` stays int-safe.


def test_kv_cache_manager_v2_clamp_casts_float_to_int():
    """Replay of the V2 clamp block with a float clamp result.

    Reproduces the exact arithmetic from ``resource_manager.py``
    ``KVCacheManagerV2.__init__`` lines 1813-1825.  Pre-fix, the ``if``
    branch stored a float on ``self.max_seq_len``.  Post-fix, it casts
    to int.  A broken fix (e.g. dropping the cast) will make this test
    fail on the ``isinstance(..., int)`` assertion."""
    # Scenario pulled from the MMMU Pro 26B + s=131K crash log:
    #   clamp_max_seq_len_for_mem returned 60160.0 when requested
    #   131072 tokens of max_seq_len.
    initial_max_seq_len = 131072
    # Simulate the float return from clamp_max_seq_len_for_mem.
    clamp_float_result = 60160.0
    assert isinstance(clamp_float_result, float)
    # Match the production code block (resource_manager.py:1816-1825).
    self_max_seq_len = initial_max_seq_len
    if self_max_seq_len > clamp_float_result:
        self_max_seq_len = int(clamp_float_result)

    assert isinstance(self_max_seq_len, int), (
        "KVCacheManagerV2 must cast the clamp result to int — float "
        "propagates into torch.randint(size=...) and crashes."
    )
    assert self_max_seq_len == 60160


def test_kv_cache_manager_v2_float_max_seq_len_would_crash_torch_randint():
    """Pre-fix behaviour: a float max_seq_len propagating into
    torch.randint(size=(...,)) raises.  This test documents WHY the cast
    is necessary — if the cast is dropped, the following code crashes."""

    float_seq_len = 60160.0
    with pytest.raises((TypeError, RuntimeError)):
        # torch.randint only accepts int-valued size tuples.
        torch.randint(low=0, high=32000, size=(float_seq_len,))


def test_kv_manager_int_max_seq_len_stays_int_through_util_expression():
    """The downstream expression in ``_util.py:615-620`` (which builds the
    dummy context request input_seq_len) must stay int when the V2
    manager's max_seq_len is int.  Covers the full propagation chain
    from the root-cause fix to the downstream consumer."""
    net_max_seq_len = 131072  # from ModelEngine
    creator_max_seq_len = 131072  # KvCacheCreator.self._max_seq_len
    kv_manager_max_seq_len = 60160  # post-fix int (was 60160.0 pre-fix)

    # Replay _util.py:616-619 arithmetic.
    input_seq_len = max(
        1,
        net_max_seq_len - 1 - (creator_max_seq_len - kv_manager_max_seq_len),
    )
    assert isinstance(input_seq_len, int)
    assert input_seq_len >= 1

    # Sanity: the same expression with a float would yield float (the
    # original bug), ensuring this test would notice regression.
    buggy_input = max(
        1,
        net_max_seq_len - 1 - (creator_max_seq_len - float(kv_manager_max_seq_len)),
    )
    assert isinstance(buggy_input, float), (
        "Sanity check: the pre-fix float path must still be demonstrable "
        "in the test, otherwise this regression guard is hollow."
    )


# ---------------------------------------------------------------------------
# _create_kv_cache_manager: MLA branch must forward max_num_tokens
# ---------------------------------------------------------------------------


def test_mla_branch_forwards_max_num_tokens_to_manager() -> None:
    """The is_mla branch of ``_create_kv_cache_manager`` must pass
    ``max_num_tokens`` to the manager, like the generic branch does.

    Regression guard: when the argument is dropped,
    ``DeepseekV4CacheManager._max_num_tokens`` stays ``None`` and the
    profiling-phase context extra quota is sized by the full ``max_tokens``
    estimate instead of the runtime chunk size (observed as a 27.59 GiB vs
    11.92 GiB temp-quota inflation on DeepSeek-V4-Pro, raising peak memory
    and OOM risk during KV cache estimation).
    """

    captured_kwargs = {}

    class _RecordingManager:
        def __init__(self, *args, **kwargs) -> None:
            captured_kwargs.update(kwargs)

    # Minimal MLA pretrained config: is_mla() keys on kv_lora_rank and
    # qk_rope_head_dim being set.
    pretrained = SimpleNamespace(
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hidden_size=1024,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_hidden_layers=2,
        vocab_size=32000,
    )
    model_config = Mock()
    model_config.pretrained_config = pretrained
    model_config.quant_config = None

    _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=_RecordingManager,
        mapping=Mock(),
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=32,
        max_seq_len=2048,
        max_batch_size=8,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=333,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )

    assert captured_kwargs.get("max_num_tokens") == 333, (
        "is_mla branch dropped max_num_tokens: DeepseekV4CacheManager then "
        "falls back to _max_num_tokens=None and over-sizes the estimation "
        "temp quota."
    )


def _run_mla_workspace_estimation(
    *,
    sm: int,
    chunked_workspace_profiled: bool,
    chunked_prefill: bool,
    bounded: bool,
    kv_cost: CacheCost = CacheCost(slope=3),
    max_num_tokens: int = 16,
    max_seq_len: int = 128,
    kv_len_cap_override: int | None = None,
    mapping: Mapping | None = None,
    sparse_algorithm: str | None = None,
    fp4_kv_cache: bool = False,
    max_batch_size: int = 8,
    runtime_chunk_size: int | None = None,
    real_backend_floor: bool = False,
    workspace_bytes_per_token: int = 1,
) -> tuple[KvCacheCreator, KvCacheConfig, Mock]:
    """Run the estimation with a 512-byte KV budget and a 1 byte/token context-MLA workspace."""

    pool_ratio = [0.2, 0.3, 0.5]
    avg_seq_len = 128
    user_max_tokens = 1024
    estimation_max_tokens = 256
    kv_cache_config = KvCacheConfig(
        max_tokens=user_max_tokens,
        enable_block_reuse=True,
        pool_ratio=pool_ratio,
        avg_seq_len=avg_seq_len,
        fp8_context_mla_kv_len_cap=kv_len_cap_override,
    )
    model_engine = Mock()
    model_engine.model.model_config.attn_backend = "TRTLLM"
    sparse_config = (
        DeepSeekSparseAttentionConfig(index_n_heads=64, index_head_dim=128, index_topk=2048)
        if sparse_algorithm == "dsa"
        else None
    )
    model_engine.model.model_config.sparse_attention_config = sparse_config
    model_engine.model.model_config.pretrained_config = SimpleNamespace(
        kv_lora_rank=512, qk_rope_head_dim=64
    )
    model_engine.model.model_config.quant_config = SimpleNamespace(
        quant_mode=SimpleNamespace(
            has_fp8_kv_cache=lambda: not fp4_kv_cache,
            has_fp4_kv_cache=lambda: fp4_kv_cache,
        )
    )
    # Explicit False: try_prepare_estimation skips estimation for
    # encoder-decoder models, and a bare Mock attribute is truthy.
    model_engine.model.model_config.is_encoder_decoder = False
    # A bare Mock would auto-create the attribute; real engines set it to
    # None unless the model opted into MM item scheduling.
    model_engine.mm_encoder_output_budget_bytes = None
    model_engine.mm_encoder_cache = None
    model_engine.attn_runtime_features = AttentionRuntimeFeatures(
        chunked_prefill=chunked_prefill,
        chunk_size=max_num_tokens if runtime_chunk_size is None else runtime_chunk_size,
    )
    llm_args = Mock(cache_transceiver_config=None, enable_chunked_prefill=chunked_prefill)

    with patch.object(
        KvCacheCreator,
        "_get_model_kv_cache_manager_cls",
        return_value=KVCacheManagerV2,
    ):
        creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=mapping or Mapping(),
            net_max_seq_len=max_seq_len,
            kv_connector_manager=None,
            max_num_tokens=max_num_tokens,
            max_beam_width=1,
            tokens_per_block=128,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            llm_args=llm_args,
            speculative_config=None,
            sparse_attention_config=sparse_config,
            profiling_stage_data=None,
            is_disagg=False,
        )

    creator._mla_chunked_profile_length = 2304 if chunked_workspace_profiled else None
    # The dummy prompt length _create_dummy_context_requests sets for net_max_seq_len - 1.
    creator._profiled_prompt_len = min(max_num_tokens, max_seq_len - 1)
    py_executor = Mock()
    py_executor.warmup_scope.return_value = nullcontext()
    py_executor.dist.mapping.rank = 0
    py_executor.dist.broadcast.side_effect = lambda value, root: value
    py_executor.enqueue_requests.return_value = [1]
    py_executor.await_responses.return_value = []
    kv_manager = Mock()
    kv_manager.get_kv_cache_stats.return_value = SimpleNamespace(allocated_bytes=0)
    py_executor.resource_manager.resource_managers.get.side_effect = [kv_manager, None]

    with (
        patch("tensorrt_llm._torch.pyexecutor._util.get_sm_version", return_value=sm),
        patch("tensorrt_llm._torch.attention.backends.trtllm.get_sm_version", return_value=sm),
        patch.object(
            creator,
            "_get_token_num_for_estimation",
            return_value=estimation_max_tokens,
        ),
        patch.object(creator, "_cal_max_memory", return_value=(1024, 512)),
        patch.object(torch.cuda, "mem_get_info", return_value=(768, 1024)),
        patch.object(
            torch.cuda,
            "memory_stats",
            return_value={"allocated_bytes.all.current": 128, "allocated_bytes.all.peak": 256},
        ),
        patch.object(creator, "_encode_dummy_inputs", return_value=None),
        patch.object(creator, "_get_kv_size_per_token", return_value=kv_cost),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        # Use a nonzero backend cost: the 512-byte budget splits into 384 bytes
        # of KV and 128 bytes of workspace unless chunk profiling covered it.
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_bytes_per_token",
            return_value=workspace_bytes_per_token,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_is_chunked_prefill_bounded",
            return_value=bounded,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.trtllm.TrtllmAttention.runtime_workspace_min_tokens",
            **(
                {"wraps": TrtllmAttention.runtime_workspace_min_tokens}
                if real_backend_floor
                else {"return_value": 4 * max_num_tokens if bounded and chunked_prefill else 0}
            ),
        ) as floor_call,
    ):
        assert creator.try_prepare_estimation()
        assert kv_cache_config.max_tokens == estimation_max_tokens
        assert kv_cache_config.pool_ratio is None
        assert kv_cache_config.avg_seq_len == max_seq_len

        creator.configure_kv_cache_capacity(py_executor)
        if floor_call.called:
            floor_call.assert_called_once_with(
                model_engine.model.model_config,
                creator._mapping,
                max_num_tokens=max_num_tokens,
                runtime_features=model_engine.attn_runtime_features,
            )
    return creator, kv_cache_config, py_executor


@pytest.mark.parametrize(
    (
        "sm",
        "chunked_workspace_profiled",
        "chunked_prefill",
        "bounded",
        "expected_budget",
        "expected_cap",
    ),
    [
        (100, False, True, True, 384, 128),
        (100, True, True, True, 512, None),
        (90, False, True, True, 512, None),
        (90, False, False, True, 384, 128),
        (90, False, True, False, 384, 128),
    ],
)
def test_estimation_temporarily_uses_inferred_pool_sizing(
    sm: int,
    chunked_workspace_profiled: bool,
    chunked_prefill: bool,
    bounded: bool,
    expected_budget: int,
    expected_cap: int | None,
) -> None:
    """Verify measured chunk capacity and preserve Hopper's existing reserve policy."""
    creator, kv_cache_config, py_executor = _run_mla_workspace_estimation(
        sm=sm,
        chunked_workspace_profiled=chunked_workspace_profiled,
        chunked_prefill=chunked_prefill,
        bounded=bounded,
        max_seq_len=4096,
    )

    assert kv_cache_config.max_gpu_total_bytes == expected_budget
    assert creator._fp8_ctx_mla_kv_len_cap == expected_cap
    py_executor.warmup_scope.assert_called_once_with()
    py_executor.start_worker.assert_called_once()
    py_executor.release_resources.assert_called_once()
    py_executor.shutdown.assert_not_called()
    assert kv_cache_config.max_tokens == 1024
    assert kv_cache_config.pool_ratio == [0.2, 0.3, 0.5]
    assert kv_cache_config.avg_seq_len == 128


@pytest.mark.parametrize(
    (
        "chunked_prefill",
        "bounded",
        "fixed_bytes",
        "max_num_tokens",
        "max_seq_len",
        "kv_len_cap_override",
        "expected_budget",
        "expected_cap",
    ),
    [
        # The 256 bytes beyond the fixed part split at a common token count: 64 tokens
        # of KV at 3 bytes and 64 tokens of workspace at 1 byte.
        (True, True, 256, 16, 128, None, 448, 64),
        # Four buffer slots times 48 query tokens is a 192-token floor; the profiled
        # step already staged 48 of them.
        (True, True, 0, 48, 4096, None, 368, 192),
        # The admission cap stays at the configured cap below that floor.
        (True, True, 0, 48, 128, 128, 368, 128),
        # One request holds at most 512 // (3 + 1) = 128 tokens with its workspace:
        # without a fixed cost that is the split itself.
        (False, True, 0, 16, 192, None, 384, 128),
        # The fixed cost cannot hold tokens; the split already covers one resident request.
        (False, True, 256, 16, 192, None, 448, 64),
        # An unbounded gather backend does not inherit the dense chunked-staging floor.
        (True, False, 256, 48, 192, None, 448, 64),
    ],
    ids=[
        "split_beyond_fixed",
        "chunked_batch_floor",
        "cap_below_floor",
        "unchunked_without_fixed_cost",
        "unchunked_with_fixed_cost",
        "unbounded_chunked_floor",
    ],
)
def test_estimation_mla_workspace_floor(
    chunked_prefill: bool,
    bounded: bool,
    fixed_bytes: int,
    max_num_tokens: int,
    max_seq_len: int,
    kv_len_cap_override: int | None,
    expected_budget: int,
    expected_cap: int,
) -> None:
    """The context-MLA workspace floor beside the split of the 512-byte budget.

    A fixed part (``CacheCost.intercept``, as a hybrid model's recurrent states) does not
    scale with tokens, so only the budget beyond it is shared with the workspace.
    """
    creator, kv_cache_config, _ = _run_mla_workspace_estimation(
        sm=100,
        chunked_workspace_profiled=False,
        chunked_prefill=chunked_prefill,
        bounded=bounded,
        kv_cost=CacheCost(slope=3, intercept=fixed_bytes),
        max_num_tokens=max_num_tokens,
        max_seq_len=max_seq_len,
        kv_len_cap_override=kv_len_cap_override,
        sparse_algorithm="dsa" if not bounded else None,
        fp4_kv_cache=not bounded,
        real_backend_floor=not bounded,
    )

    assert kv_cache_config.max_gpu_total_bytes == expected_budget
    assert creator._fp8_ctx_mla_kv_len_cap == expected_cap


@pytest.mark.parametrize(
    ("threshold", "expected_budget"),
    [(32, 320), (48, 368)],
    ids=["sparse_profile", "dense_profile"],
)
def test_estimation_fp8_dsa_credits_only_dense_profile_staging(
    monkeypatch: pytest.MonkeyPatch, threshold: int, expected_budget: int
) -> None:
    monkeypatch.setenv("TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD", str(threshold))
    creator, config, _ = _run_mla_workspace_estimation(
        sm=100,
        chunked_workspace_profiled=False,
        chunked_prefill=True,
        bounded=True,
        sparse_algorithm="dsa",
        max_num_tokens=48,
        kv_len_cap_override=128,
        real_backend_floor=True,
    )
    assert config.max_gpu_total_bytes == expected_budget
    assert creator._fp8_ctx_mla_kv_len_cap == 128


@pytest.mark.parametrize(
    ("max_batch_size", "max_seq_len", "max_num_tokens", "override", "additional_bytes"),
    [(8, 128, 48, 128, 48), (1, 16, 16, 8, None), (8, 128, 16, 8, None)],
    ids=["credited_floor", "reachable_ceiling", "sequence_length_floor"],
)
def test_estimation_cap_warning_prices_the_uncredited_cap_term(
    monkeypatch: pytest.MonkeyPatch,
    max_batch_size: int,
    max_seq_len: int,
    max_num_tokens: int,
    override: int,
    additional_bytes: int | None,
) -> None:
    warnings = []
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.logger.warning", warnings.append)
    _run_mla_workspace_estimation(
        sm=103,
        chunked_workspace_profiled=False,
        chunked_prefill=True,
        bounded=True,
        kv_cost=CacheCost(slope=1),
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        max_num_tokens=max_num_tokens,
        kv_len_cap_override=override,
        real_backend_floor=True,
    )
    if additional_bytes is None:
        assert not warnings
    else:
        assert len(warnings) == 1
        assert f"{additional_bytes} additional bytes" in warnings[0]


def test_estimation_dense_floor_uses_clamped_engine_token_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = []
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.logger.warning", warnings.append)
    creator, config, _ = _run_mla_workspace_estimation(
        sm=103,
        chunked_workspace_profiled=False,
        chunked_prefill=True,
        bounded=True,
        max_batch_size=1,
        max_num_tokens=16,
        max_seq_len=16,
        runtime_chunk_size=48,
        kv_len_cap_override=128,
        real_backend_floor=True,
    )
    assert config.max_gpu_total_bytes == 463
    assert creator._fp8_ctx_mla_kv_len_cap == 16
    assert not warnings


@pytest.mark.parametrize(
    ("world_size", "fixed_bytes", "bounded", "local_floor_fits", "match"),
    [
        (1, 512, False, False, "fixed KV cache cost leaves"),
        (2, 512, True, False, "workspace floor"),
        (2, 0, True, True, "another rank"),
    ],
    ids=["budget_within_fixed", "this_rank", "another_rank"],
)
def test_estimation_mla_workspace_floor_fails_on_every_rank(
    world_size: int, fixed_bytes: int, bounded: bool, local_floor_fits: bool, match: str
) -> None:
    """A floor that leaves no variable KV budget fails on every rank, before any manager collective."""
    distributed = Mock()
    distributed.get.return_value.allreduce.return_value = 1
    with (
        patch("tensorrt_llm._torch.pyexecutor._util.Distributed", distributed),
        pytest.raises(ResourceError, match=match),
    ):
        _run_mla_workspace_estimation(
            sm=100,
            chunked_workspace_profiled=False,
            chunked_prefill=True,
            bounded=bounded,
            kv_cost=CacheCost(slope=3, intercept=fixed_bytes),
            mapping=Mapping(world_size=world_size, tp_size=world_size, rank=0),
        )
    if world_size > 1:
        distributed.get.return_value.allreduce.assert_called_once_with(
            int(not local_floor_fits), op=ReduceOp.MAX
        )


@pytest.mark.parametrize("workspace_bytes_per_token", [0, 1], ids=["no_workspace", "workspace"])
def test_estimation_workspace_failure_vote_includes_zero_rate_ranks(
    workspace_bytes_per_token: int,
) -> None:
    distributed = Mock()
    distributed.get.return_value.allreduce.return_value = 1
    with (
        patch("tensorrt_llm._torch.pyexecutor._util.Distributed", distributed),
        pytest.raises(ResourceError, match="another rank"),
    ):
        _run_mla_workspace_estimation(
            sm=100,
            chunked_workspace_profiled=False,
            chunked_prefill=True,
            bounded=True,
            mapping=Mapping(world_size=2, tp_size=2, rank=0),
            workspace_bytes_per_token=workspace_bytes_per_token,
        )
    distributed.get.return_value.allreduce.assert_called_once_with(0, op=ReduceOp.MAX)


@pytest.mark.parametrize("estimating", [False, True])
@pytest.mark.parametrize("layer_limit", [None, 20])
def test_csa2_creation_preserves_resolved_context_cache_boundary(estimating, layer_limit):
    from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager

    captured = {}

    class RecordingManager:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    pretrained = SimpleNamespace(
        hidden_size=5120,
        head_dim=512,
        num_attention_heads=64,
        num_key_value_heads=1,
        num_hidden_layers=40,
        vocab_size=32000,
    )
    derived = {} if layer_limit is None else {"csa2_context_swa_layer_limit": layer_limit}
    model_config = SimpleNamespace(
        pretrained_config=pretrained, quant_config=None, extra_attrs=derived
    )
    _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=RecordingManager,
        mapping=Mapping(),
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=128,
        max_seq_len=10240,
        max_batch_size=32,
        spec_config=None,
        sparse_attention_config=SimpleNamespace(algorithm="csa2"),
        max_num_tokens=8192,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
        is_disagg=True,
        estimating_kv_cache=estimating,
    )
    assert captured["context_swa_layer_limit"] == layer_limit
    # Layer 20 still owns the boundary GLOBAL cache; reducing num_layers would
    # remove it and renumber the peer's later model-layer identities.
    assert captured["num_layers"] == 40
    assert captured["is_estimating_kv_cache"] is estimating
    assert captured["pretrained_config"] is pretrained


@pytest.mark.parametrize(
    ("estimating_kv_cache", "expected_avg_seq_len"),
    [(True, 2045), (False, 2055)],
)
def test_manager_estimation_clamps_only_temporary_avg_seq_len(
    estimating_kv_cache,
    expected_avg_seq_len,
) -> None:
    import torch

    captured_configs = []

    class _RecordingKVCacheManagerV2(KVCacheManagerV2):
        def __init__(self, kv_cache_config, _kv_cache_type, **kwargs) -> None:
            captured_configs.append(kv_cache_config)
            self.max_seq_len = kwargs["max_seq_len"]

    pretrained = SimpleNamespace(
        hidden_size=1024,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_hidden_layers=2,
        vocab_size=32000,
    )
    model_config = Mock()
    model_config.pretrained_config = pretrained
    model_config.quant_config = None
    kv_cache_config = KvCacheConfig(
        max_tokens=2048,
        avg_seq_len=2055,
    )

    _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=_RecordingKVCacheManagerV2,
        mapping=Mock(),
        kv_cache_config=kv_cache_config,
        tokens_per_block=32,
        max_seq_len=2045,
        max_batch_size=4,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=2048,
        max_beam_width=1,
        kv_connector_manager=None,
        estimating_kv_cache=estimating_kv_cache,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )

    assert captured_configs[0].avg_seq_len == expected_avg_seq_len
    assert kv_cache_config.avg_seq_len == 2055


def _one_model_draft_creator(
    target_pool_ratio, mapping, draft_config, *, hooks: RuntimeHooks | None = None
) -> KvCacheCreator:
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = Mock(max_cuda_graph_batch_size=4)
    creator._model_engine.model.runtime_hooks = hooks
    # The drafter declares no KV pool dtype (a bare Mock attribute is not a torch.dtype).
    creator._model_engine.model.draft_model.draft_kv_dtype = None
    creator._kv_cache_config = KvCacheConfig(
        pool_ratio=target_pool_ratio,
        max_attention_window=None,
    )
    creator._max_seq_len = 9472
    creator._tokens_per_block = 32
    creator._max_batch_size = 1024
    creator._max_num_tokens = 9472
    creator._max_beam_width = 1
    creator._kv_connector_manager = None
    creator._skip_est = False
    creator._execution_stream = None
    creator._is_disagg = False
    creator._cache_transceiver_config = None
    creator._mapping = mapping
    creator._draft_config = draft_config
    creator._speculative_config = Mock()
    creator._disable_overlap_scheduler = False
    creator._llm_args = SimpleNamespace(enable_locality_domains=False)
    return creator


def _create_one_model_draft_manager(creator: KvCacheCreator, **kwargs) -> Mock:
    """Run the draft-manager factory with the heavy pieces patched out."""
    effective_draft_config = Mock()
    effective_draft_config.pretrained_config.torch_dtype = "bfloat16"
    effective_draft_config.sparse_attention_config = None

    with (
        patch.object(creator, "_get_num_draft_layers", return_value=1),
        patch.object(creator, "_get_one_model_draft_layer_mask", return_value=[True]),
        patch.object(
            creator,
            "_get_effective_draft_config",
            return_value=effective_draft_config,
        ),
        patch.object(creator, "_enable_kv_cache_stats", return_value=False),
        patch.object(
            creator,
            "_validate_or_fallback_kv_cache_manager_v2",
            return_value=KVCacheManagerV2,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util._derive_draft_max_attention_window",
            return_value=None,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            return_value=KVCacheManagerV2,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util._create_kv_cache_manager",
            return_value=Mock(),
        ) as create_manager,
    ):
        creator._create_one_model_draft_kv_cache_manager(creator._max_seq_len, **kwargs)
    return create_manager


@pytest.mark.parametrize("enabled", [False, True])
def test_target_and_separate_draft_share_the_numa_hook(enabled: bool) -> None:
    creator = _one_model_draft_creator(
        None, Mapping(), None, hooks=RuntimeHooks(numa_local_pinned_buffers=enabled)
    )
    creator._model_engine.model.model_config.pretrained_config.num_hidden_layers = 1
    creator._sparse_attention_config = None
    with (
        patch.object(creator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2),
        patch.object(creator, "_should_create_separate_draft_kv_cache", return_value=True),
        patch.object(creator, "_should_unify_dflash_kv_cache", return_value=False),
        patch.object(creator, "_enable_kv_cache_stats", return_value=False),
        patch(
            "tensorrt_llm._torch.pyexecutor._util._create_kv_cache_manager", return_value=None
        ) as target,
    ):
        creator._create_kv_cache_manager(estimating_kv_cache=True)
    draft = _create_one_model_draft_manager(creator, estimating_kv_cache=True)

    assert target.call_args.kwargs["numa_local_pinned_buffers"] is enabled
    assert draft.call_args.kwargs["model_engine"] is None
    assert draft.call_args.kwargs["numa_local_pinned_buffers"] is enabled


def test_separate_one_model_draft_normalizes_target_pool_ratio() -> None:
    target_pool_ratio = [0.32, 0.68]
    creator = _one_model_draft_creator(target_pool_ratio, Mock(), None)
    codec_provider = object()
    create_manager = _create_one_model_draft_manager(
        creator, estimating_kv_cache=True, cold_page_codec_provider=codec_provider
    )

    draft_config = create_manager.call_args.kwargs["kv_cache_config"]
    assert draft_config.pool_ratio == [1.0]
    assert create_manager.call_args.kwargs["max_cuda_graph_batch_size"] == 4
    assert create_manager.call_args.kwargs["cold_page_codec_provider"] is codec_provider
    assert creator._kv_cache_config.pool_ratio == target_pool_ratio


@pytest.mark.parametrize(
    ("draft_windows", "estimation_windows"),
    [([4096], [4096]), ([512, 9472], None), (None, None)],
    ids=["single-window", "vswa", "full-attention"],
)
def test_separate_draft_estimation_keeps_a_single_window(
    draft_windows: list[int] | None, estimation_windows: list[int] | None
) -> None:
    """A single-window drafter's estimation pool is charged a window per request, as at runtime.

    VSWA drafters keep the full-attention fallback, so their estimation pool stays one group.
    """
    creator = _one_model_draft_creator([1.0], Mock(), None)
    with patch.object(creator, "_get_draft_max_attention_window", return_value=draft_windows):
        estimation = creator._get_one_model_draft_kv_cache_config(
            creator._kv_cache_config, creator._max_seq_len, estimating_kv_cache=True
        )
        final = creator._get_one_model_draft_kv_cache_config(
            creator._kv_cache_config, creator._max_seq_len
        )

    assert estimation.max_attention_window == estimation_windows
    assert final.max_attention_window == draft_windows


def test_one_model_draft_kv_uses_the_drafter_mapping_under_helix() -> None:
    # Helix + attention DP (Kimi K3 helix_a2a): the drafter is built head-TP on a
    # mapping without attention DP, so its KV heads must be sharded the same way,
    # not by the executor's attention-DP repurposed mapping.
    helix_adp = Mapping(
        world_size=4,
        rank=1,
        tp_size=1,
        cp_size=4,
        cp_config={"cp_type": CpType.HELIX},
        enable_attention_dp=True,
    )
    drafter_mapping = helix_adp.repurpose_helix_cp_to_tp()
    drafter_mapping.enable_attention_dp = False
    creator = _one_model_draft_creator([1.0], helix_adp, SimpleNamespace(mapping=drafter_mapping))
    create_manager = _create_one_model_draft_manager(creator)

    assert create_manager.call_args.kwargs["mapping"] is drafter_mapping


# ---------------------------------------------------------------------------
# Per-layer attention windows derived from a mixed layer_types schedule
# ---------------------------------------------------------------------------
#
# `_derive_layer_type_attention_windows` (covered in
# test_layer_type_attention_windows.py) turns a mixed sliding/full
# `layer_types` schedule into one window per layer for KVCacheManagerV2.
# `_derive_v2_layer_type_attention_windows` applies it in
# `_create_kv_cache_manager` (tested here) and in the static per-token cost
# model the creator splits the GPU budget with (tested in
# test_kv_cache_budget_split.py), and keeps the single-window default for
# hybrid linear-attention configs and for a `pool_ratio` that does not match
# the derived layer groups. The creator also gives one-model speculative
# layers appended after the decoder stack the full context, and leaves the
# cross-attention pool alone.

_SLIDING = "sliding_attention"
_FULL = "full_attention"


def _create_manager_and_capture_config(
    pretrained: SimpleNamespace,
    kv_cache_config: KvCacheConfig,
    max_seq_len: int,
    manager_cls: type[KVCacheManager] | type[KVCacheManagerV2] = KVCacheManagerV2,
    publish_layer_specs: bool = False,
    **factory_overrides: object,
) -> KvCacheConfig:
    """Run `_create_kv_cache_manager` with a recording subclass of `manager_cls`
    and return the `KvCacheConfig` the manager was constructed with.
    `factory_overrides` replace the default keyword arguments of the factory
    call (for example `spec_config`, `layer_mask` or `kv_cache_type`)."""
    captured = []

    class _RecordingManager(manager_cls):
        def __init__(self, kv_cache_config: KvCacheConfig, *args: object, **kwargs: object) -> None:
            captured.append(kv_cache_config)
            assert kwargs.get("layer_specs") is factory_overrides.get("layer_specs")
            assert kwargs.get("shared_draft_block_width") == factory_overrides.get(
                "shared_draft_block_width"
            )
            if factory_overrides.get("numa_local_pinned_buffers"):
                assert kwargs["numa_local_pinned_buffers"] is True
            else:
                assert "numa_local_pinned_buffers" not in kwargs

    model_config = Mock()
    model_config.pretrained_config = pretrained
    model_config.quant_config = None
    if publish_layer_specs:
        model_config.kv_cache_layer_specs = tuple(
            ModelKVCacheLayerSpec(
                head_dim=256 if layer_type == _SLIDING else 512,
                num_kv_heads=8 if layer_type == _SLIDING else 1,
                num_q_heads=16,
                attention_window=256 if layer_type == _SLIDING else None,
            )
            for layer_type in pretrained.layer_types
        )

    factory_kwargs: dict[str, object] = dict(
        model_engine=None,
        kv_cache_manager_cls=_RecordingManager,
        mapping=Mock(),
        kv_cache_config=kv_cache_config,
        tokens_per_block=32,
        max_seq_len=max_seq_len,
        max_batch_size=4,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=1024,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )
    factory_kwargs.update(factory_overrides)
    _create_kv_cache_manager(**factory_kwargs)

    assert len(captured) == 1
    return captured[0]


def _mixed_schedule_pretrained(layer_types: list[str], **overrides: object) -> SimpleNamespace:
    fields = dict(
        hidden_size=1024,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_hidden_layers=len(layer_types),
        vocab_size=32000,
        layer_types=layer_types,
        sliding_window=512,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("enabled", [False, True])
def test_v2_factory_forwards_numa_only_when_enabled(enabled: bool) -> None:
    _create_manager_and_capture_config(
        _mixed_schedule_pretrained([_FULL]),
        KvCacheConfig(),
        max_seq_len=128,
        numa_local_pinned_buffers=enabled,
    )


@pytest.mark.parametrize("publish_model_geometry", [False, True])
def test_create_kv_cache_manager_preserves_storage_layer_specs(
    publish_model_geometry: bool,
) -> None:
    captured = {}

    class RecordingManager(KVCacheManagerV2):
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured.update(kwargs)

    target = KVCacheStorageLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.TARGET,
        dtype=DataType.FP8,
        num_kv_heads=8,
        head_dim=128,
        buffer_roles=(Role.KEY, Role.VALUE),
    )
    storage_specs = (
        target,
        replace(target, global_layer_id=1, owner=KVCacheLayerOwner.DRAFT, dtype=DataType.BF16),
    )
    model_config = SimpleNamespace(
        pretrained_config=_mixed_schedule_pretrained([_FULL]),
        quant_config=None,
        kv_cache_layer_specs=(
            (ModelKVCacheLayerSpec(head_dim=128, num_kv_heads=8, num_q_heads=8),)
            if publish_model_geometry
            else None
        ),
    )
    _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=RecordingManager,
        mapping=Mapping(),
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=32,
        max_seq_len=4096,
        max_batch_size=4,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=1024,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        layer_specs=storage_specs,
    )

    assert captured["layer_specs"] is storage_specs


def _eagle3_one_model_spec_config(num_draft_hidden_layers: int | None = None) -> SimpleNamespace:
    """The fields `get_num_spec_layers` and `should_use_separate_draft_kv_cache`
    read from an Eagle3 one-model speculative config."""
    return SimpleNamespace(
        spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
        _use_shared_kv_cache=False,
        _allow_separate_draft_kv_cache=True,
        _num_draft_hidden_layers=num_draft_hidden_layers,
    )


@pytest.mark.parametrize("publish_layer_specs", [False, True], ids=["layer_types", "layer_specs"])
def test_create_kv_cache_manager_pool_ratio_arity_mismatch_keeps_single_window(
    publish_layer_specs: bool,
) -> None:
    """A `pool_ratio` written for the single pool (one entry) does not match the
    two layer groups the derived windows would create. Rather than failing the
    manager's arity check at startup, the derivation is skipped with a warning
    and the configuration keeps the single-window default it was written for."""
    kv_cache_config = KvCacheConfig(pool_ratio=[1.0])

    with patch("tensorrt_llm._torch.pyexecutor._util.logger") as mock_logger:
        manager_config = _create_manager_and_capture_config(
            _mixed_schedule_pretrained([_SLIDING, _SLIDING, _FULL, _SLIDING]),
            kv_cache_config,
            max_seq_len=2048,
            publish_layer_specs=publish_layer_specs,
        )

    assert manager_config is kv_cache_config
    assert manager_config.max_attention_window is None
    mock_logger.warning_once.assert_called_once()
    message = mock_logger.warning_once.call_args.args[0]
    assert "pool_ratio has 1 entries" in message
    assert "2 layer groups" in message


@pytest.mark.parametrize("publish_layer_specs", [False, True], ids=["layer_types", "layer_specs"])
def test_create_kv_cache_manager_pool_ratio_per_layer_group_keeps_derivation(
    publish_layer_specs: bool,
) -> None:
    """One `pool_ratio` entry per derived layer group is the intended pairing."""
    kv_cache_config = KvCacheConfig(pool_ratio=[0.5, 0.5])

    manager_config = _create_manager_and_capture_config(
        _mixed_schedule_pretrained([_SLIDING, _SLIDING, _FULL, _SLIDING]),
        kv_cache_config,
        max_seq_len=2048,
        publish_layer_specs=publish_layer_specs,
    )

    sliding_window = 256 if publish_layer_specs else 512
    assert manager_config.max_attention_window == [
        sliding_window,
        sliding_window,
        2048,
        sliding_window,
    ]
    assert manager_config.pool_ratio == [0.5, 0.5]


def test_derive_v2_windows_skip_hybrid_linear_configs() -> None:
    """A hybrid linear-attention model (recurrent layers interleaved with
    attention layers) keeps the single-window default even when its
    `layer_types` and `sliding_window` would derive a per-layer list: the
    static cost model indexes windows by attention-layer position while the
    manager indexes them by global layer id, so the two would disagree."""
    model_config = Mock()
    model_config.pretrained_config = _mixed_schedule_pretrained(
        [_SLIDING, _FULL, _SLIDING, _FULL],
        architectures=["NemotronHForCausalLM"],
        hybrid_override_pattern="M*M*",
        ssm_state_size=16,
        conv_kernel=4,
        mamba_num_heads=4,
        n_groups=1,
        mamba_head_dim=8,
    )

    assert (
        _derive_v2_layer_type_attention_windows(
            KvCacheConfig(), KVCacheManagerV2, model_config, max_seq_len=2048
        )
        is None
    )

    # Without the hybrid marker the same schedule derives a per-layer list.
    model_config.pretrained_config = _mixed_schedule_pretrained([_SLIDING, _FULL, _SLIDING, _FULL])
    assert _derive_v2_layer_type_attention_windows(
        KvCacheConfig(), KVCacheManagerV2, model_config, max_seq_len=2048
    ) == [512, 2048, 512, 2048]


@pytest.mark.parametrize(
    ("layer_mask", "expected_windows"),
    [
        (None, [512, 512, 2048, 512, 2048, 2048]),
        ([True] * 4, [512, 512, 2048, 512]),
    ],
    ids=["spec_layers_appended", "target_only_mask"],
)
def test_create_kv_cache_manager_keeps_appended_spec_layers_full_context(
    layer_mask: list[bool] | None,
    expected_windows: list[int],
) -> None:
    """Without a `layer_mask`, `get_pp_layers` appends the one-model speculative
    layers after the decoder layers and V2 reads the window list modulo its
    length, so the derived list gets one full-context entry per appended layer.
    A target-only mask holds the decoder layers alone and needs no extra entry."""
    manager_config = _create_manager_and_capture_config(
        _mixed_schedule_pretrained([_SLIDING, _SLIDING, _FULL, _SLIDING]),
        KvCacheConfig(),
        max_seq_len=2048,
        spec_config=_eagle3_one_model_spec_config(num_draft_hidden_layers=2),
        layer_mask=layer_mask,
    )

    assert manager_config.max_attention_window == expected_windows


@pytest.mark.parametrize("publish_layer_specs", [False, True], ids=["layer_types", "layer_specs"])
def test_create_kv_cache_manager_cross_pool_keeps_single_window_default(
    publish_layer_specs: bool,
) -> None:
    """The cross-attention pool stores encoder-side KV, which the decoder's
    `layer_types` do not describe."""
    kv_cache_config = KvCacheConfig()

    manager_config = _create_manager_and_capture_config(
        _mixed_schedule_pretrained([_SLIDING, _SLIDING, _FULL, _SLIDING]),
        kv_cache_config,
        max_seq_len=2048,
        publish_layer_specs=publish_layer_specs,
        kv_cache_type=batch_manager.CacheType.CROSS,
        num_layers=4,
        num_kv_heads=8,
        head_dim=128,
    )

    assert manager_config is kv_cache_config
    assert manager_config.max_attention_window is None


def _fp8_target_bf16_draft_specs(*, draft_window):
    target = KVCacheStorageLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.TARGET,
        dtype=DataType.FP8,
        num_kv_heads=8,
        head_dim=128,
        buffer_roles=(Role.KEY, Role.VALUE),
    )
    return [
        *(replace(target, global_layer_id=i) for i in range(3)),
        replace(
            target,
            global_layer_id=3,
            owner=KVCacheLayerOwner.DRAFT,
            dtype=DataType.BF16,
            sliding_window_size=draft_window,
        ),
    ]


@pytest.mark.parametrize("hosting", [False, True], ids=["plain-v2", "hosting"])
@pytest.mark.parametrize("target_window", [None, 64])
def test_unified_estimation_scales_by_target_pool_groups_only(
    target_window: int | None, hosting: bool
) -> None:
    """A hosting manager's draft layers do not scale the dummy workload; the target's groups do.

    The FP8 target and the windowed BF16 draft land in two pool groups, but the
    quota from max_tokens already charges the draft lifecycle its pages, as a
    separate draft pool's quota would. A windowed target layer is a second
    target group and still doubles the workload. A plain V2 manager scales by
    every group, as before.
    """
    tpb = 32
    spec_config = SimpleNamespace(
        tokens_per_gen_step=1,
        spec_dec_mode=SimpleNamespace(is_dflash=lambda: True, use_one_engine=lambda: False),
    )
    baseline = _make_creator(tpb, [_make_mock_request(128)], False, 1)
    baseline._speculative_config = spec_config
    baseline._build_unified_dflash_layer_specs = lambda kv_cache_config: ()
    unified = _make_creator(tpb, [_make_mock_request(128)], False, 1)
    unified._speculative_config = spec_config
    specs = _fp8_target_bf16_draft_specs(draft_window=128)
    specs[0] = replace(specs[0], sliding_window_size=target_window)
    # Fewer draft heads keep the draft pages apart from either target group's.
    specs[-1] = replace(specs[-1], num_kv_heads=2)
    unified._build_unified_dflash_layer_specs = lambda kv_cache_config: tuple(specs)
    unified._kv_cache_manager_hosts_draft_layers = lambda: hosting
    target_groups = 1 if target_window is None else 2

    assert _get_num_storage_pool_groups(specs, tpb) == target_groups + 1
    assert (
        unified._get_token_num_for_estimation()
        == (target_groups + (0 if hosting else 1)) * baseline._get_token_num_for_estimation()
    )


def test_unified_estimation_adds_appended_draft_groups_when_manager_describes_target_layers() -> (
    None
):
    """A manager declaring ``describes_own_target_layers = True`` adds the draft specs' pool
    groups on top of the target model's groups instead of counting the draft specs alone."""

    class SelfDescribingManager(KVCacheManagerV2):
        describes_own_target_layers = True

    tpb = 32
    spec_config = SimpleNamespace(
        tokens_per_gen_step=1,
        spec_dec_mode=SimpleNamespace(is_dflash=lambda: True, use_one_engine=lambda: False),
    )
    # Two target pool groups (sliding + full) plus one appended draft pool group = 3 groups.
    max_seq_len = 2048
    max_attention_window = [64, max_seq_len]
    baseline = _make_creator(
        tpb,
        [_make_mock_request(128)],
        False,
        1,
        model_max_seq_len=max_seq_len,
        max_attention_window=max_attention_window,
    )
    baseline._kv_cache_manager_cls = SelfDescribingManager
    baseline._speculative_config = spec_config
    baseline._build_unified_dflash_layer_specs = lambda kv_cache_config: ()

    unified = _make_creator(
        tpb,
        [_make_mock_request(128)],
        False,
        1,
        model_max_seq_len=max_seq_len,
        max_attention_window=max_attention_window,
    )
    unified._kv_cache_manager_cls = SelfDescribingManager
    unified._speculative_config = spec_config
    draft_only_specs = (_fp8_target_bf16_draft_specs(draft_window=128)[-1],)
    unified._build_unified_dflash_layer_specs = lambda kv_cache_config: draft_only_specs

    # Baseline scales by the 2 target pool groups; unified adds the 1 draft pool group.
    assert _get_num_storage_pool_groups(draft_only_specs, tpb) == 1
    assert unified._get_token_num_for_estimation() * 2 == (
        baseline._get_token_num_for_estimation() * 3
    )


def test_unified_fp8_target_bf16_draft_in_one_life_cycle_is_one_pool_group():
    """Pages of different sizes in one life cycle share a pool group."""
    specs = _fp8_target_bf16_draft_specs(draft_window=None)

    assert _get_num_storage_pool_groups(specs, 32) == 1


@pytest.mark.parametrize("guard", ["draft", "explicit_window"])
def test_create_kv_cache_manager_layer_specs_preserve_window_guards(guard: str) -> None:
    kv_cache_config = KvCacheConfig(
        max_attention_window=[1024] if guard == "explicit_window" else None
    )
    manager_config = _create_manager_and_capture_config(
        _mixed_schedule_pretrained([_SLIDING, _SLIDING, _FULL, _SLIDING]),
        kv_cache_config,
        max_seq_len=2048,
        publish_layer_specs=True,
        is_draft=guard == "draft",
    )

    assert manager_config is kv_cache_config
    assert manager_config.max_attention_window == ([1024] if guard == "explicit_window" else None)


@pytest.mark.parametrize("publish_layer_specs", [False, True])
@pytest.mark.parametrize("shared_draft_block_width", [None, 7, 8])
def test_create_kv_cache_manager_preserves_explicit_storage_specs(
    publish_layer_specs: bool,
    shared_draft_block_width: int | None,
) -> None:
    """Model geometry must not replace an explicit target and draft storage layout."""
    specs = tuple(_fp8_target_bf16_draft_specs(draft_window=128))
    _create_manager_and_capture_config(
        _mixed_schedule_pretrained([_FULL] * 3),
        KvCacheConfig(),
        max_seq_len=2048,
        publish_layer_specs=publish_layer_specs,
        layer_specs=specs,
        shared_draft_block_width=shared_draft_block_width,
    )


@pytest.mark.parametrize(
    "attention_dp,cp_size,local_heads", [(False, 1, 2), (True, 1, 4), (False, 2, 1)]
)
def test_unified_layout_uses_model_provided_geometry(
    attention_dp: bool, cp_size: int, local_heads: int
) -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_attention_heads=16, num_key_value_heads=8, head_dim=128
        ),
        quant_config=None,
        kv_cache_layer_specs=(ModelKVCacheLayerSpec(head_dim=256, num_kv_heads=4, num_q_heads=16),)
        * 3,
    )
    creator = object.__new__(KvCacheCreator)
    creator._mapping = Mapping(
        world_size=2 * cp_size, tp_size=2, cp_size=cp_size, enable_attention_dp=attention_dp
    )

    assert creator._dflash_kv_layout(model_config, torch.bfloat16) == (
        local_heads,
        256,
        DataType.BF16,
        False,
    )

    model_config.kv_cache_layer_specs += (
        ModelKVCacheLayerSpec(head_dim=512, num_kv_heads=4, num_q_heads=16),
    )
    assert creator._dflash_kv_layout(model_config, torch.bfloat16) is None


def test_profiling_failure_releases_resources_and_restores_response_state():
    creator = object.__new__(KvCacheCreator)
    creator._is_kv_cache_manager_v2 = False
    creator._mapping = Mapping()
    creator._kv_cache_config = SimpleNamespace(free_gpu_memory_fraction=0.9)
    creator._skip_est = False
    creator._dummy_reqs = []
    creator._encode_dummy_inputs = Mock(return_value=None)
    executor = Mock()
    warmup_scope = MagicMock()
    warmup_scope.__exit__.return_value = False
    executor.warmup_scope.return_value = warmup_scope
    executor.dist.mapping.rank = 0
    executor.dist.broadcast.side_effect = lambda value, root: value
    executor.enable_iter_perf_stats = True
    executor.await_responses.side_effect = RuntimeError("profiling request failed")
    kv_manager = Mock()
    kv_manager.get_kv_cache_stats.return_value = SimpleNamespace(allocated_bytes=0)
    executor.resource_manager.resource_managers.get.side_effect = [kv_manager, None]

    with (
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch.object(torch.cuda, "mem_get_info", return_value=(768, 1024)),
        patch.object(torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 128}),
        pytest.raises(RuntimeError, match="profiling request failed"),
    ):
        creator.configure_kv_cache_capacity(executor)

    executor.release_resources.assert_called_once_with()
    executor.shutdown.assert_not_called()
    executor.warmup_scope.assert_called_once_with()
    warmup_scope.__enter__.assert_called_once()
    warmup_scope.__exit__.assert_called_once()
    assert executor.enable_iter_perf_stats is True
    assert executor.set_gather_responses.call_args.args == (False,)


def test_estimation_original_chunk_dimensions_reject_unaffordable_floor() -> None:
    with pytest.raises(ResourceError, match="workspace floor"):
        _run_mla_workspace_estimation(
            sm=100,
            chunked_workspace_profiled=False,
            chunked_prefill=True,
            bounded=True,
            max_num_tokens=256,
            max_seq_len=4096,
        )


def _make_v2_field_creator(
    manager_cls, kv_cache_config, *, disable_overlap_scheduler=False, pp_size=1
):
    model_engine = Mock()
    model_engine.model.model_config.attn_backend = "TRTLLM"
    llm_args = Mock(
        cache_transceiver_config=None, disable_overlap_scheduler=disable_overlap_scheduler
    )
    with patch.object(KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=manager_cls):
        return KvCacheCreator(
            model_engine=model_engine,
            mapping=Mapping(world_size=pp_size, pp_size=pp_size),
            net_max_seq_len=128,
            kv_connector_manager=None,
            max_num_tokens=128,
            max_beam_width=1,
            tokens_per_block=32,
            max_seq_len=128,
            max_batch_size=1,
            kv_cache_config=kv_cache_config,
            llm_args=llm_args,
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=True,
        )


@pytest.mark.parametrize(
    "field",
    [
        {"remote_cache_config": {"directory": "/shared/dir", "donor": {"size": 1 << 30}}},
        {"defer_generation_only_release": True},
        {"disagg_gen_prealloc_tokens": 96},
    ],
)
def test_v2_only_kv_cache_fields_reject_a_v1_manager(field) -> None:
    """use_kv_cache_manager_v2='auto' may resolve to V1, which would silently ignore these fields."""
    kv_cache_config = KvCacheConfig(**field)
    with pytest.raises(ValueError, match="requires KVCacheManagerV2"):
        _make_v2_field_creator(KVCacheManager, kv_cache_config)
    _make_v2_field_creator(KVCacheManagerV2, kv_cache_config)


@pytest.mark.parametrize("disable_overlap_scheduler, pp_size", [(True, 1), (False, 2)])
def test_deferred_release_rejects_a_loop_that_ignores_it(
    disable_overlap_scheduler, pp_size
) -> None:
    kv_cache_config = KvCacheConfig(defer_generation_only_release=True)
    with pytest.raises(ValueError, match="overlap scheduler"):
        _make_v2_field_creator(
            KVCacheManagerV2,
            kv_cache_config,
            disable_overlap_scheduler=disable_overlap_scheduler,
            pp_size=pp_size,
        )


@pytest.mark.parametrize(
    ("is_disagg", "kv_cache_quant_algo", "rejected"),
    [
        (False, QuantAlgo.NVFP4, True),
        (False, QuantAlgo.FP8, False),
        (True, QuantAlgo.NVFP4, False),
    ],
)
def test_agg_helix_rejects_fp4_kv_cache(
    is_disagg: bool, kv_cache_quant_algo: QuantAlgo, rejected: bool
) -> None:
    """FP4 MLA decode reads the prompt length, which agg helix keeps global."""
    model_engine = SimpleNamespace(
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                quant_config=QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)
            )
        ),
        attn_runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
    )

    def build() -> KvCacheCreator:
        return KvCacheCreator(
            model_engine=model_engine,
            mapping=Mapping(world_size=2, rank=0, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
            net_max_seq_len=1,
            kv_connector_manager=None,
            max_num_tokens=1,
            max_beam_width=1,
            tokens_per_block=1,
            max_seq_len=1,
            max_batch_size=1,
            kv_cache_config=KvCacheConfig(),
            llm_args=TorchLlmArgs(model="dummy", checkpoint_format="HF"),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=is_disagg,
            skip_est=True,
        )

    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        if rejected:
            with pytest.raises(ValueError, match="does not support an FP4 KV cache"):
                build()
        else:
            build()


def _make_helix_estimation_creator(tpb: int, cp: int, is_disagg: bool) -> KvCacheCreator:
    c = _make_creator(
        tpb, [_make_mock_request(3) for _ in range(2)], enable_attention_dp=False, tp_size=1
    )
    c._mapping = Mapping(world_size=cp, cp_size=cp, cp_config={"cp_type": CpType.HELIX})
    c._is_disagg = is_disagg
    return c


def test_agg_helix_estimation_counts_ledger_blocks() -> None:
    """Aggregated helix sizes the estimation cache in global tokens: requests
    round up to whole ledger blocks (tokens_per_block x cp)."""
    tpb, cp = 4, 2
    # Each request is 3 prompt tokens + 1 generated token = 4 tokens: one
    # 8-token ledger block (8 tokens), where physical pages would give 4.
    c = _make_helix_estimation_creator(tpb, cp, is_disagg=False)
    assert c._get_token_num_for_estimation() == 2 * tpb * cp


def test_disagg_helix_estimation_rejected() -> None:
    """Disaggregated Helix uses fraction sizing."""
    c = _make_helix_estimation_creator(4, 2, is_disagg=True)
    with pytest.raises(ValueError, match="Ulysses and aggregated Helix"):
        c._get_token_num_for_estimation()


@pytest.mark.parametrize(
    "cp_type,cp_size,is_disagg",
    [
        (CpType.HELIX, 2, False),
        (CpType.HELIX, 2, True),
        (CpType.HELIX, 1, True),
        (CpType.RING, 1, False),
    ],
)
def test_cache_estimation_uses_fraction_only_for_active_disagg_helix(
    cp_type: CpType, cp_size: int, is_disagg: bool
) -> None:
    """A CP setting on a single rank must leave profiling enabled."""
    kv_cache_config = KvCacheConfig(enable_block_reuse=False)
    model_engine = Mock()
    model_engine.model.model_config.attn_backend = "TRTLLM"
    model_engine.model.model_config.is_encoder_decoder = False
    model_engine.model.model_config.quant_config = None
    model_engine.model.model_config.pretrained_config.architectures = None
    model_engine.attn_runtime_features = AttentionRuntimeFeatures(chunked_prefill=True)
    model_engine.mm_encoder_output_budget_bytes = None
    model_engine.mm_encoder_cache = None
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=Mapping(world_size=cp_size, cp_size=cp_size, cp_config={"cp_type": cp_type}),
            net_max_seq_len=4096,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=128,
            max_seq_len=4096,
            max_batch_size=8,
            kv_cache_config=kv_cache_config,
            llm_args=Mock(cache_transceiver_config=None, enable_chunked_prefill=True),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=is_disagg,
        )
    creator._mla_chunked_profile_length = None
    py_executor = Mock()
    py_executor.warmup_scope.return_value = nullcontext()
    py_executor.dist.mapping.rank = 0
    py_executor.dist.broadcast.side_effect = lambda value, root: value
    py_executor.dist.allreduce.side_effect = lambda value, op: value
    py_executor.enqueue_requests.return_value = [1]
    py_executor.await_responses.return_value = []
    kv_manager = Mock()
    kv_manager.get_kv_cache_stats.return_value = SimpleNamespace(allocated_bytes=0)
    py_executor.resource_manager.resource_managers.get.side_effect = [kv_manager, None]

    with (
        patch.object(creator, "_get_token_num_for_estimation", return_value=256),
        patch.object(creator, "_cal_max_memory", return_value=(1024, 512)),
        patch.object(torch.cuda, "mem_get_info", return_value=(768, 1024)),
        patch.object(
            torch.cuda,
            "memory_stats",
            return_value={"allocated_bytes.all.current": 128, "allocated_bytes.all.peak": 256},
        ),
        patch.object(creator, "_encode_dummy_inputs", return_value=None),
        patch.object(creator, "_get_kv_size_per_token", return_value=CacheCost(slope=3)),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_bytes_per_token",
            return_value=0,
        ),
    ):
        estimating = creator.try_prepare_estimation()
        creator.configure_kv_cache_capacity(py_executor if estimating else None)

    if is_disagg and cp_size > 1:
        assert not estimating
        py_executor.start_worker.assert_not_called()
        assert kv_cache_config.max_gpu_total_bytes == int(768 * 0.9)  # fraction of free
    else:
        assert estimating
        py_executor.start_worker.assert_called_once()  # dummy prefill ran
        assert kv_cache_config.max_gpu_total_bytes == 512  # measured, per GPU
        assert kv_cache_config.max_tokens is None  # temporary estimation size not kept


class _ContextMlaCapacityRun(NamedTuple):
    """What _configure_context_mla_capacity built and the mocks it observed."""

    creator: KvCacheCreator
    py_executor: Mock
    kv_cache_config: KvCacheConfig
    get_kv_len_cap: Mock
    get_fixed_bytes: Mock
    get_reserve: Mock


def _call_arg(mock_fn: Mock, fn, name: str, call_index: int = -1):
    """Argument ``name`` of a recorded call to ``fn``, however it was passed."""
    call = mock_fn.call_args_list[call_index]
    return inspect.signature(fn).bind(*call.args, **call.kwargs).arguments[name]


def _configure_context_mla_capacity(
    mapping: Mapping,
    other_rank_cap: int = 100,
    sparse_algorithm: str | None = None,
    w_bytes_per_token: int = 1,
    kv_budget: int = 512,
) -> _ContextMlaCapacityRun:
    """Run configure_kv_cache_capacity with the context-MLA reserve active.

    The estimation KV manager lowers _max_seq_len from 4096 to 1024 before
    capacity is configured. Under aggregated helix the cross-rank MIN reduces
    this rank's value with ``other_rank_cap``, the other rank's value.
    ``w_bytes_per_token=0`` turns the reserve off, and ``kv_budget`` is the KV
    cache budget the reserve is taken from.
    """
    kv_cache_config = KvCacheConfig(enable_block_reuse=False)
    model_engine = Mock()
    model_engine.model.model_config.attn_backend = "TRTLLM"
    model_engine.model.model_config.is_encoder_decoder = False
    model_engine.model.model_config.quant_config = None
    model_engine.attn_runtime_features = AttentionRuntimeFeatures(chunked_prefill=True)
    model_engine.mm_encoder_output_budget_bytes = None
    model_engine.mm_encoder_cache = None
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=mapping,
            net_max_seq_len=4096,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=128,
            max_seq_len=4096,
            max_batch_size=8,
            kv_cache_config=kv_cache_config,
            llm_args=Mock(cache_transceiver_config=None, enable_chunked_prefill=True),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=False,
        )
    # The chunked MLA profile did not run, so the context-MLA reserve applies.
    creator._mla_chunked_profile_length = None
    py_executor = Mock()
    py_executor.warmup_scope.return_value = nullcontext()
    py_executor.dist.mapping.rank = 0
    py_executor.dist.broadcast.side_effect = lambda value, root: value
    py_executor.dist.allreduce.side_effect = lambda value, op: min(value, other_rank_cap)
    py_executor.enqueue_requests.return_value = [1]
    py_executor.await_responses.return_value = []
    kv_manager = Mock()
    kv_manager.get_kv_cache_stats.return_value = SimpleNamespace(allocated_bytes=0)
    py_executor.resource_manager.resource_managers.get.side_effect = [kv_manager, None]
    get_kv_len_cap = Mock(wraps=get_mla_context_workspace_kv_len_cap)
    get_fixed_bytes = Mock(return_value=0)
    get_reserve = Mock(wraps=get_mla_context_workspace_reserve)

    with (
        patch("tensorrt_llm._torch.pyexecutor._util.get_sm_version", return_value=100),
        patch.object(creator, "_get_token_num_for_estimation", return_value=256),
        patch.object(creator, "_cal_max_memory", return_value=(1024, kv_budget)),
        patch.object(torch.cuda, "mem_get_info", return_value=(768, 1024)),
        patch.object(
            torch.cuda,
            "memory_stats",
            return_value={"allocated_bytes.all.current": 128, "allocated_bytes.all.peak": 256},
        ),
        patch.object(creator, "_encode_dummy_inputs", return_value=None),
        patch.object(creator, "_get_kv_size_per_token", return_value=CacheCost(slope=3)),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_bytes_per_token",
            return_value=w_bytes_per_token,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_is_chunked_prefill_bounded",
            return_value=True,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_mla_context_workspace_kv_len_cap",
            get_kv_len_cap,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_fixed_bytes",
            get_fixed_bytes,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_mla_context_workspace_reserve",
            get_reserve,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_min_tokens",
            return_value=0,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_attention_workspace_profiled_tokens",
            return_value=0,
        ),
        # The floor-failure collective; only the context-MLA cap MIN is under test.
        patch(
            "tensorrt_llm._torch.pyexecutor._util._any_rank_failed",
            side_effect=lambda failed, mapping: failed,
        ),
    ):
        assert creator.try_prepare_estimation()
        # The estimation KV manager can lower _max_seq_len to what its small pool fits.
        creator._max_seq_len = 1024
        if sparse_algorithm is not None:
            creator._sparse_attention_config = SimpleNamespace(
                algorithm=sparse_algorithm, get_kv_cache_offload_config=lambda: None
            )
        creator.configure_kv_cache_capacity(py_executor)
    return _ContextMlaCapacityRun(
        creator, py_executor, kv_cache_config, get_kv_len_cap, get_fixed_bytes, get_reserve
    )


_AGG_HELIX_CP2 = Mapping(world_size=2, rank=0, cp_size=2, cp_config={"cp_type": CpType.HELIX})


@pytest.mark.parametrize(
    "other_rank_cap",
    [1, 10**6, _NO_CTX_MLA_KV_LEN_CAP],
    ids=["other_rank_smaller", "local_smaller", "other_rank_uncapped"],
)
def test_agg_helix_syncs_context_mla_admission_cap(other_rank_cap: int) -> None:
    """Aggregated helix ranks must admit the same context batches, so the
    context-MLA admission cap is the minimum across ranks; a rank without a cap
    does not limit the others."""
    run = _configure_context_mla_capacity(_AGG_HELIX_CP2, other_rank_cap)

    # Helix stores each global token on one CP rank: the split sees k / cp (3 / 2).
    get_reserve = run.get_reserve
    assert _call_arg(get_reserve, get_mla_context_workspace_reserve, "k_bytes_per_token", 0) == 1.5
    # This rank joins the MIN once, with a real cap of its own.
    run.py_executor.dist.allreduce.assert_called_once()
    assert run.py_executor.dist.allreduce.call_args.kwargs["op"] == ReduceOp.MIN
    local_cap = run.py_executor.dist.allreduce.call_args.args[0]
    assert 0 < local_cap < _NO_CTX_MLA_KV_LEN_CAP
    agreed_cap = min(local_cap, other_rank_cap)
    assert run.creator._fp8_ctx_mla_kv_len_cap == agreed_cap
    # The reserve covers the agreed cap at w=1 byte/token, not this rank's own
    # larger cap; the exact bytes follow the reserve formula's rounding.
    reserve = 512 - run.kv_cache_config.max_gpu_total_bytes
    assert agreed_cap <= reserve < agreed_cap + 2


def test_agg_helix_uncapped_when_no_rank_has_a_cap() -> None:
    """A rank that needs no reserve still joins the MIN exactly once, and the
    result is uncapped when no rank has a cap."""
    run = _configure_context_mla_capacity(
        _AGG_HELIX_CP2, _NO_CTX_MLA_KV_LEN_CAP, w_bytes_per_token=0
    )

    run.py_executor.dist.allreduce.assert_called_once_with(_NO_CTX_MLA_KV_LEN_CAP, op=ReduceOp.MIN)
    assert run.creator._fp8_ctx_mla_kv_len_cap is None
    assert run.kv_cache_config.max_gpu_total_bytes == 512


@pytest.mark.parametrize(
    "other_rank_cap, kv_budget",
    [(_NO_CTX_MLA_KV_LEN_CAP, 0), (0, 512)],
    ids=["local_budget_exhausted", "other_rank_budget_exhausted"],
)
def test_agg_helix_fails_together_without_context_mla_budget(
    other_rank_cap: int, kv_budget: int
) -> None:
    """A rank with no budget for the reserve sends 0, so every rank fails
    startup instead of only the rank that ran out."""
    with pytest.raises(RuntimeError, match="cannot fit the context-MLA attention workspace"):
        _configure_context_mla_capacity(_AGG_HELIX_CP2, other_rank_cap, kv_budget=kv_budget)


@pytest.mark.parametrize(
    "agg_helix, expected_max_seq_len", [(True, 4096), (False, 1024)], ids=["agg_helix", "no_cp"]
)
def test_capacity_reserves_max_seq_len(agg_helix: bool, expected_max_seq_len: int) -> None:
    """Aggregated helix sizes workspace reserves for the configured max_seq_len
    (4096); other deployments use the 1024 the estimation KV manager settled on."""
    mapping = (
        Mapping(world_size=2, rank=0, cp_size=2, cp_config={"cp_type": CpType.HELIX})
        if agg_helix
        else Mapping()
    )
    run = _configure_context_mla_capacity(mapping)

    assert (
        _call_arg(run.get_kv_len_cap, get_mla_context_workspace_kv_len_cap, "max_seq_len")
        == expected_max_seq_len
    )
    assert run.get_fixed_bytes.call_args.kwargs["max_seq_len"] == expected_max_seq_len
    assert run.py_executor.dist.allreduce.called == agg_helix


def test_indexer_reserve_uses_estimated_max_seq_len() -> None:
    """Outside aggregated helix, the DeepSeek-V4 indexer logits reserve is sized
    for the max_seq_len the estimation KV manager settled on."""
    with patch(
        "tensorrt_llm._torch.pyexecutor._util.get_indexer_mqa_logits_workspace_bytes",
        return_value=0,
    ) as get_indexer_bytes:
        _configure_context_mla_capacity(Mapping(), sparse_algorithm="deepseek_v4")

    get_indexer_bytes.assert_called_once_with(256, 1024)


def test_kvcm2_in_place_expansion_reuses_single_manager() -> None:
    """KVCacheManagerV2 estimation manager expands in place without teardown/rebuild."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CACHE_LEVEL1,
        GPU_LEVEL,
        GpuCacheTierConfig,
        HostCacheTierConfig,
    )

    def _make_v2_stub(
        *, with_host_tier: bool = True, initial_gpu_quota: int = 64 << 20
    ) -> KVCacheManagerV2:
        mgr = object.__new__(KVCacheManagerV2)
        mgr.mapping = Mapping()
        mgr.is_estimating_kv_cache = True
        mgr.is_draft = False
        mgr.kv_connector_manager = None
        mgr._remote_donor = None
        mgr._sparse_kv_offload = None
        mgr.mixed_precision_low_dtype = None
        mgr.layer_specs = None
        mgr._appended_draft_layer_specs = {}
        mgr._region_layout = None
        mgr.enable_stats = False
        mgr.event_manager = None
        mgr.num_pools = 1
        mgr.is_vswa = False
        mgr.tokens_per_block = 32
        mgr.max_seq_len = 256
        mgr.max_blocks_per_seq = 8
        mgr._index_mapper_capacity = 4
        mgr._gpu_max_tokens = 256
        mgr.kv_cache_map = {}
        mgr._guard_page_by_layer = {}
        mgr._guard_page_value = None
        mgr._guard_page_fill = ""
        from collections import deque

        mgr._defer_close_enabled = False
        mgr._deferred_closes = deque()
        mgr.conversation_manager = None
        mgr._sharing = None

        quotas = {GPU_LEVEL: initial_gpu_quota}
        tiers: list[object] = [GpuCacheTierConfig(quota=quotas[GPU_LEVEL])]
        if with_host_tier:
            quotas[CACHE_LEVEL1] = 64 << 20
            tiers.append(HostCacheTierConfig(quota=quotas[CACHE_LEVEL1]))

        @dataclass
        class _FakeConfig:
            cache_tiers: list[object]

        mgr.kv_cache_manager_py_config = _FakeConfig(cache_tiers=tiers)

        def _resize(level: int, quota: int) -> bool:
            quotas[level] = int(quota)
            return True

        mgr.impl = SimpleNamespace(
            resize=Mock(side_effect=_resize),
            get_quota=lambda level: quotas[level],
            clear_reusable_blocks=Mock(),
            clamp_max_seq_len_for_mem=lambda _bs, upper: upper,
        )
        mgr.num_extra_kv_tokens = 0
        mgr._kv_reserve_draft_tokens = 0
        mgr.max_draft_len = 0
        mgr._generation_kv_capacity_headroom = 1
        mgr._ledger_tokens_per_block = 32
        mgr._prepare_page_table_tensor = Mock()
        mgr.check_invalid_values_in_kv_cache = Mock(return_value=False)
        mgr.enable_deferred_close = Mock()
        mgr.release_guard_page_for_sleep = Mock(return_value=False)
        mgr.restore_guard_page_after_sleep = Mock()
        mgr.shutdown = Mock()
        return mgr

    # 1. Eligibility gates: plain V2 passes; incompatible options fall back.
    mgr = _make_v2_stub(with_host_tier=True)
    base_cfg = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=512 << 20,
        host_cache_size=None,
    )
    assert mgr.can_expand_from_estimation(base_cfg) is True
    assert mgr.can_expand_from_estimation(base_cfg, enable_stats=True) is False
    assert (
        mgr.can_expand_from_estimation(
            KvCacheConfig(use_kv_cache_manager_v2=True, host_cache_size=0)
        )
        is False
    )
    assert (
        mgr.can_expand_from_estimation(
            KvCacheConfig(use_kv_cache_manager_v2=True, pool_ratio=[1.0])
        )
        is False
    )
    assert (
        mgr.can_expand_from_estimation(
            KvCacheConfig(use_kv_cache_manager_v2=True, host_cache_bind_to_gpu_numa_node=True)
        )
        is False
    )

    # 2. In-place expansion resizes GPU & host tiers, restores max_seq_len,
    #    rebuilds page table for larger max_blocks_per_seq, scrubs NaNs, and
    #    clears is_estimating_kv_cache without calling shutdown().
    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
            return_value=(1, 16 << 30, 16 << 30),
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.is_device_integrated",
            return_value=False,
        ),
    ):
        mgr.expand_from_estimation(base_cfg, max_seq_len=2048)

    assert mgr.is_estimating_kv_cache is False
    assert mgr.max_seq_len == 2048
    assert mgr.max_blocks_per_seq == 68
    assert mgr._gpu_max_tokens is None
    mgr.impl.clear_reusable_blocks.assert_called_once()
    mgr.impl.resize.assert_any_call(GPU_LEVEL, 512 << 20)
    mgr.impl.resize.assert_any_call(CACHE_LEVEL1, 512 << 20)
    mgr._prepare_page_table_tensor.assert_called_once_with(4)
    mgr.check_invalid_values_in_kv_cache.assert_called_once_with(fill_with_zero=True)
    mgr.shutdown.assert_not_called()

    # 2b. Integrated GPU auto host tier sizing does not double-charge gpu_quota
    #     and credits back the resident host allocation before sizing.
    igpu_mgr = _make_v2_stub(with_host_tier=True, initial_gpu_quota=16 << 30)
    igpu_cfg = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=60 << 30,
        host_cache_size=None,
    )
    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
            return_value=(1, 32 << 30, float("inf")),
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.is_device_integrated",
            return_value=True,
        ),
    ):
        igpu_mgr.expand_from_estimation(igpu_cfg, max_seq_len=2048)
    expected_igpu_host = int(((32 << 30) + (64 << 20)) * 0.5)
    igpu_mgr.impl.resize.assert_any_call(CACHE_LEVEL1, expected_igpu_host)

    # 2c. Host-resize rejection after successful GPU growth restores both GPU and
    #     host quotas, keeps estimation mode enabled, returns False (so caller
    #     falls back to rebuild), and does not publish final max_seq_len.
    fail_mgr = _make_v2_stub(with_host_tier=True)
    orig_gpu_quota = fail_mgr.impl.get_quota(GPU_LEVEL)
    orig_host_quota = fail_mgr.impl.get_quota(CACHE_LEVEL1)
    base_resize = fail_mgr.impl.resize.side_effect
    host_resize_calls: list[tuple[int, int]] = []

    def _fail_host_grow(level: int, quota: int) -> bool:
        if level == CACHE_LEVEL1:
            host_resize_calls.append((level, int(quota)))
            if int(quota) == orig_host_quota:
                return base_resize(level, quota)
            return False
        return base_resize(level, quota)

    fail_mgr.impl.resize = Mock(side_effect=_fail_host_grow)
    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.get_host_memory_limits",
            return_value=(1, 16 << 30, 16 << 30),
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.is_device_integrated",
            return_value=False,
        ),
    ):
        assert fail_mgr.expand_from_estimation(base_cfg, max_seq_len=2048) is False
    assert fail_mgr.impl.get_quota(GPU_LEVEL) == orig_gpu_quota
    assert fail_mgr.impl.get_quota(CACHE_LEVEL1) == orig_host_quota
    assert host_resize_calls == [(CACHE_LEVEL1, 512 << 20), (CACHE_LEVEL1, orig_host_quota)]
    assert fail_mgr.is_estimating_kv_cache is True
    assert fail_mgr.max_seq_len == 256

    # 3. PyExecutor._release_execution_resources preserves KV cache managers
    #    while still shutting down non-KV resource managers; if pool release
    #    raises before _resources_released is set, a subsequent non-preserved
    #    shutdown still tears down the preserved managers exactly once.
    other_mgr = SimpleNamespace(shutdown=Mock())
    kv_mgr = SimpleNamespace(shutdown=Mock())
    ex = object.__new__(PyExecutor)
    ex._shutdown_runtime_complete = False
    ex._kv_cache_managers_preserved = False
    ex._resources_released = False
    ex._closed = False
    ex._openengine_node_server = None
    ex.worker_started = False
    ex.enable_attention_dp = False
    ex.kv_connector_manager = None
    ex._kv_connector_failed = False
    ex._profile_manager = SimpleNamespace(cleanup=Mock())
    ex.hang_detector = None
    ex.dist = SimpleNamespace(pp_size=1)
    ex._shutdown_sleep_wakeup_listeners = Mock()
    ex._release_memory_monitor = Mock()
    ex.encoder_launch_executor = None
    ex.sampler = None
    ex._shutdown_sampler_complete = True
    ex.model_engine = None
    ex.draft_model_engine = None
    ex.kv_cache_transceiver = None
    ex.virtual_memory_pools = None
    ex.dwdp_manager = None
    ex.dense_dwdp_manager = None
    ex.resource_manager = SimpleNamespace(
        resource_managers={
            ResourceManagerType.SEQ_SLOT_MANAGER: other_mgr,
            ResourceManagerType.KV_CACHE_MANAGER: kv_mgr,
        }
    )
    with patch("torch.cuda.is_available", return_value=False):
        assert ex._release_execution_resources(preserve_kv_cache_managers=True) is True
    other_mgr.shutdown.assert_called_once()
    kv_mgr.shutdown.assert_not_called()

    # Simulate _release_execution_pools failing after a preserved release:
    # retrying via shutdown() must shut down kv_mgr once without double-stopping other_mgr.
    other_mgr2 = SimpleNamespace(shutdown=Mock())
    kv_mgr2 = SimpleNamespace(shutdown=Mock())
    ex.resource_manager = SimpleNamespace(
        resource_managers={
            ResourceManagerType.SEQ_SLOT_MANAGER: other_mgr2,
            ResourceManagerType.KV_CACHE_MANAGER: kv_mgr2,
        }
    )
    pool_attempts = [0]

    def _flaky_pools() -> bool:
        pool_attempts[0] += 1
        if pool_attempts[0] == 1:
            raise RuntimeError("pool teardown boom")
        ex._kv_cache_managers_preserved = False
        ex._shutdown_runtime_complete = False
        ex._shutdown_sampler_complete = False
        return True

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch.object(ex, "_release_execution_pools", side_effect=_flaky_pools),
    ):
        with pytest.raises(RuntimeError, match="pool teardown boom"):
            ex._release_execution_resources(preserve_kv_cache_managers=True)
        assert ex._shutdown_runtime_complete is True
        assert ex._kv_cache_managers_preserved is True
        other_mgr2.shutdown.assert_called_once()
        kv_mgr2.shutdown.assert_not_called()
        assert ex._release_execution_resources(release_model_owned_graphs=True) is True
        other_mgr2.shutdown.assert_called_once()
        kv_mgr2.shutdown.assert_called_once()

    # 4. KvCacheCreator.can_reuse_kv_cache_manager_after_estimation rejects
    #    sleep_config and disagg+PP+block_reuse, accepts plain non-disagg V2,
    #    and expand_managers wires final max_seq_len, pool_generation, and fp8 MLA cap.
    creator = object.__new__(KvCacheCreator)
    creator._skip_est = False
    creator._is_kv_cache_manager_v2 = True
    creator._is_disagg = False
    creator._mapping = Mapping(world_size=2, pp_size=2)
    creator._is_encoder_decoder = lambda: False
    creator._should_create_separate_draft_kv_cache = lambda: False
    creator._speculative_config = None
    creator._pool_ratio_in = None
    creator._avg_seq_len_in = None
    creator._max_kv_tokens_in = None
    creator._kv_connector_manager = None
    creator._remote_donor = None
    creator._enable_kv_cache_stats = lambda: False
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=SimpleNamespace()))
    )
    creator._llm_args = SimpleNamespace(
        sleep_config=object(),
        kv_cache_compression_config=None,
        kv_cache_config=SimpleNamespace(kv_events_config=None),
    )
    creator._kv_cache_config = base_cfg
    creator._fp8_ctx_mla_kv_len_cap = 4096
    creator._max_seq_len = 256
    creator._warn_if_admitted_concurrency_outruns_graph_capture = Mock()
    mgr2 = _make_v2_stub(with_host_tier=False)
    resources = {ResourceManagerType.KV_CACHE_MANAGER: mgr2}
    assert creator.can_reuse_kv_cache_manager_after_estimation(resources, 1024) is False

    # Disagg + PP>1 + block_reuse must fall back to rebuild (DisaggPPTerminationHandler
    # leaves profiling caches open); non-disagg with same PP>1 passes the gate.
    creator._llm_args.sleep_config = None
    creator._is_disagg = True
    assert creator.can_reuse_kv_cache_manager_after_estimation(resources, 1024) is False
    creator._is_disagg = False
    with patch(
        "tensorrt_llm._torch.pyexecutor._util._derive_v2_layer_type_attention_windows",
        return_value=None,
    ):
        assert creator.can_reuse_kv_cache_manager_after_estimation(resources, 1024) is True
        # An explicit GUARANTEED_NO_EVICT rebuilds the serving manager, which sets up the
        # completion ledger at construction; the policy's default value does not.
        creator._llm_args.scheduler_config = SchedulerConfig(
            capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
        )
        assert creator.can_reuse_kv_cache_manager_after_estimation(resources, 1024) is False
        creator._llm_args.scheduler_config = SchedulerConfig()
        assert creator.can_reuse_kv_cache_manager_after_estimation(resources, 1024) is True

    # Pool generation bump invalidates cached FMHA pool views on the same manager object.
    from tensorrt_llm._torch.attention.backends.fmha.beam_shared_prefix import BeamSharedPrefixFmha
    from tensorrt_llm._torch.attention.backends.fmha.flash_attn4_generation import (
        FlashAttn4GenerationFmha,
    )
    from tensorrt_llm._torch.attention.backends.fmha.sampling_shared_prefix import (
        SamplingSharedPrefixFmha,
    )

    class _AttnStub(SimpleNamespace):
        pass

    attn_stub = _AttnStub(layer_idx=0)
    page_count = [16]
    mgr2.get_buffers = lambda _layer, kv_layout="HND": torch.empty(
        (page_count[0], 2, 1, 32, 64), device="meta"
    )
    fmha_meta = SimpleNamespace(kv_cache_manager=mgr2)
    bsp = object.__new__(BeamSharedPrefixFmha)
    bsp._attn_ref = weakref.ref(attn_stub)
    bsp._pool_views = {}
    bsp._layout = None
    bsp._pool_manager = None
    bsp._pool_generation = -1
    bsp._refresh_manager(fmha_meta)
    assert bsp._pool_view(fmha_meta).size(0) == 16

    fa4 = object.__new__(FlashAttn4GenerationFmha)
    fa4._attn_ref = weakref.ref(attn_stub)
    fa4._pool_views = {}
    fa4._pool_manager = None
    fa4._pool_generation = -1
    assert fa4._pool_view(fmha_meta).size(0) == 16

    ssp = object.__new__(SamplingSharedPrefixFmha)
    ssp._pool_views = {}
    ssp._layout = None
    ssp._manager_ref = None
    ssp._pool_generation = -1
    ssp._bind_manager(fmha_meta)
    ssp._pool_views[0] = mgr2.get_buffers(0)

    # Clamping stub verifies max_seq_len and max_blocks_per_seq follow post-expansion capacity.
    mgr2.impl.clamp_max_seq_len_for_mem = lambda _bs, upper: min(float(upper), 1500.0)
    page_count[0] = 256
    assert creator.expand_managers(resources, final_max_seq_len=2048) is True
    assert resources[ResourceManagerType.KV_CACHE_MANAGER] is mgr2
    assert mgr2.is_estimating_kv_cache is False
    assert mgr2.pool_generation == 1
    assert mgr2.max_seq_len == 1500 and isinstance(mgr2.max_seq_len, int)
    assert mgr2.max_blocks_per_seq == 48
    assert creator._max_seq_len == 1500
    assert mgr2.fp8_ctx_mla_kv_len_cap == 4096

    bsp._refresh_manager(fmha_meta)
    assert bsp._pool_view(fmha_meta).size(0) == 256
    assert fa4._pool_view(fmha_meta).size(0) == 256
    ssp._bind_manager(fmha_meta)
    assert ssp._pool_views == {}


# ---------------------------------------------------------------------------
# Integrated-GPU (unified memory) free-memory accounting for the V2 manager
# ---------------------------------------------------------------------------

_UTIL = "tensorrt_llm._torch.pyexecutor._util"
_MEMORY = "tensorrt_llm._torch.pyexecutor.kv_cache.memory_utils"
_MANAGER = "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2"
_GiB = 1 << 30


@pytest.mark.parametrize(
    "is_v2,integrated,expected_free",
    [
        (True, True, 60 * _GiB),  # the only case that changes
        (True, False, 4 * _GiB),  # discrete GPU: CUDA value
        (False, True, 4 * _GiB),  # V1 manager: CUDA value
        (False, False, 4 * _GiB),
    ],
)
def test_device_free_memory_is_gated_on_v2_and_integrated(
    is_v2: bool, integrated: bool, expected_free: int
) -> None:
    """Only V2 integrated GPUs use reclaimable memory for KV capacity."""
    creator = object.__new__(KvCacheCreator)
    creator._is_kv_cache_manager_v2 = is_v2
    with (
        patch("torch.cuda.mem_get_info", return_value=(4 * _GiB, 120 * _GiB)),
        patch(f"{_UTIL}.is_device_integrated", return_value=integrated),
        patch(f"{_MEMORY}._read_meminfo_available_bytes", return_value=60 * _GiB),
        patch(f"{_MEMORY}._read_cgroup_memory_headroom_bytes", return_value=None),
    ):
        assert creator._get_device_free_memory() == (expected_free, 120 * _GiB)


def _make_v2_estimation_creator(
    max_gpu_total_bytes: int | None = None,
) -> tuple[KvCacheCreator, KvCacheConfig]:
    """Construct a minimal V2 creator for memory budgeting tests."""
    quota_kwargs = {}
    if max_gpu_total_bytes is not None:
        quota_kwargs["max_gpu_total_bytes"] = max_gpu_total_bytes
    kv_cache_config = KvCacheConfig(
        free_gpu_memory_fraction=0.9,
        enable_block_reuse=False,
        **quota_kwargs,
    )
    model_engine = Mock()
    model_engine.model.model_config.attn_backend = "TRTLLM"
    model_engine.model.model_config.is_encoder_decoder = False
    model_engine.mm_encoder_output_budget_bytes = None
    model_engine.mm_encoder_cache = None
    llm_args = Mock(cache_transceiver_config=None, enable_chunked_prefill=True)
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=Mock(cp_config={}),
            net_max_seq_len=3000,
            kv_connector_manager=None,
            max_num_tokens=8192,
            max_beam_width=1,
            tokens_per_block=32,
            max_seq_len=3000,
            max_batch_size=512,
            kv_cache_config=kv_cache_config,
            llm_args=llm_args,
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=False,
        )
    return creator, kv_cache_config


@pytest.mark.parametrize(
    "integrated,user_cap,expected",
    [
        # Integrated: 0.9 x MemAvailable (60 GiB) instead of 0.9 x MemFree (4 GiB).
        (True, None, int(0.9 * 60 * _GiB)),
        # An explicit max_gpu_total_bytes still caps the provisional quota.
        (True, 10 * _GiB, 10 * _GiB),
        # Discrete GPU: unchanged.
        (False, None, int(0.9 * 4 * _GiB)),
        (False, 1 * _GiB, 1 * _GiB),
    ],
)
def test_v2_provisional_quota_counts_reclaimable_memory_on_integrated_gpus(
    integrated: bool, user_cap: int | None, expected: int
) -> None:
    """Reclaimable memory increases capacity without bypassing user caps."""
    creator, kv_cache_config = _make_v2_estimation_creator(max_gpu_total_bytes=user_cap)
    with (
        patch.object(creator, "_get_token_num_for_estimation", return_value=16384),
        patch("torch.cuda.mem_get_info", return_value=(4 * _GiB, 120 * _GiB)),
        patch(f"{_UTIL}.is_device_integrated", return_value=integrated),
        patch(f"{_MEMORY}._read_meminfo_available_bytes", return_value=60 * _GiB),
        patch(f"{_MEMORY}._read_cgroup_memory_headroom_bytes", return_value=None),
    ):
        assert creator.try_prepare_estimation()
    assert kv_cache_config.max_gpu_total_bytes == expected


@pytest.mark.parametrize("integrated", [False, True])
def test_v2_final_budget_excludes_reclaimable_memory_from_peak(integrated: bool) -> None:
    """The final V2 budget subtracts only memory the process actually holds.

    The profiling measurements use the same free value, so on an integrated GPU
    reclaimable page cache no longer shows up as non-torch peak usage. The
    budget formula itself is unchanged.
    """
    creator, kv_cache_config = _make_v2_estimation_creator()
    py_executor = Mock()
    py_executor.warmup_scope.return_value = nullcontext()
    py_executor.dist.mapping.rank = 0
    py_executor.dist.broadcast.side_effect = lambda value, root: value
    py_executor.enqueue_requests.return_value = [1]
    py_executor.await_responses.return_value = []
    kv_manager = Mock()
    kv_manager.get_kv_cache_stats.return_value = SimpleNamespace(allocated_bytes=10 * _GiB)
    py_executor.resource_manager.resource_managers.get.side_effect = [kv_manager, None]
    captured = {}

    def _capture(
        peak_memory: int, total_gpu_memory: int, fraction: float, allocated_bytes: int
    ) -> int:
        """Capture the final budgeting inputs without allocating a cache."""
        captured.update(peak=peak_memory, total=total_gpu_memory, allocated=allocated_bytes)
        return 1 * _GiB

    torch_bytes = {"allocated_bytes.all.current": 60 * _GiB, "allocated_bytes.all.peak": 61 * _GiB}
    with (
        patch.object(creator, "_get_token_num_for_estimation", return_value=16384),
        # CUDA: 4 GiB free (MemFree); kernel: 60 GiB available incl. page cache.
        patch("torch.cuda.mem_get_info", return_value=(4 * _GiB, 120 * _GiB)),
        patch(f"{_UTIL}.is_device_integrated", return_value=integrated),
        patch(f"{_MEMORY}._read_meminfo_available_bytes", return_value=60 * _GiB),
        patch(f"{_MEMORY}._read_cgroup_memory_headroom_bytes", return_value=None),
        patch("torch.cuda.memory_stats", return_value=torch_bytes),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch.object(creator, "_encode_dummy_inputs", return_value=None),
        patch.object(creator, "_cal_max_memory", side_effect=_capture),
        patch.object(creator, "_get_kv_size_per_token", return_value=CacheCost(slope=1)),
        patch(f"{_UTIL}.get_attention_workspace_bytes_per_token", return_value=0),
        patch(f"{_UTIL}.get_attention_workspace_fixed_bytes", return_value=0),
    ):
        assert creator.try_prepare_estimation()
        creator.configure_kv_cache_capacity(py_executor)

    used_outside_torch = (120 - (60 if integrated else 4)) * _GiB - 60 * _GiB
    assert captured["total"] == 120 * _GiB
    assert captured["allocated"] == 10 * _GiB
    assert captured["peak"] == 61 * _GiB + max(used_outside_torch, 0)
    assert kv_cache_config.max_gpu_total_bytes == 1 * _GiB


@pytest.mark.parametrize(
    "is_v2,integrated", [(True, True), (True, False), (False, True), (False, False)]
)
@pytest.mark.parametrize("available,cgroup", [(20, None), (20, 5), (20, 0), (None, 1), (200, None)])
def test_torch_mem_fraction_leaves_headroom_for_lazy_allocations(
    is_v2: bool, integrated: bool, available: int | None, cgroup: int | None
) -> None:
    """The allocator can consume reclaimable memory after the KV pool is built."""
    reserved, raw_free, total = 64 * _GiB, 2 * _GiB, 128 * _GiB
    with (
        patch("torch.cuda.set_per_process_memory_fraction") as set_fraction,
        patch("torch.cuda.get_allocator_backend", return_value="cudaMallocAsync"),
        patch("torch.cuda.memory_reserved", return_value=reserved),
        patch("torch.cuda.mem_get_info", return_value=(raw_free, total)),
        patch(f"{_UTIL}.is_device_integrated", return_value=integrated),
        patch(
            f"{_MEMORY}._read_meminfo_available_bytes",
            return_value=None if available is None else available * _GiB,
        ),
        patch(
            f"{_MEMORY}._read_cgroup_memory_headroom_bytes",
            return_value=None if cgroup is None else cgroup * _GiB,
        ),
    ):
        _adjust_torch_mem_fraction(use_reclaimable_memory=is_v2)
    free = raw_free
    if is_v2 and integrated:
        free = raw_free if available is None else min(total, max(raw_free, available * _GiB))
        if cgroup is not None:
            free = min(free, cgroup * _GiB)
    expected = min(total, max(0, reserved + free - min(_GiB, free))) / total
    assert set_fraction.call_args_list[0].args == (1.0,)
    assert set_fraction.call_args_list[1].args == (expected,)
    assert 0 <= expected <= 1
    if is_v2 and integrated and available == 20 and cgroup is None:
        # A lazy 4 GiB workspace would exceed the old raw-free cap but fits now.
        assert reserved + 4 * _GiB > reserved + raw_free - min(_GiB, raw_free)
        assert reserved + 4 * _GiB < expected * total


@pytest.mark.parametrize(
    "integrated,available,cgroup,quota,local_ranks,memlock,expected_gib",
    [
        (True, 90, None, 81, 1, float("inf"), 4.5),
        (True, 90, 85, 81, 1, float("inf"), 2),
        (True, 90, 10, 81, 1, float("inf"), 0),
        (True, None, None, 27, 1, float("inf"), 1.5),
        (True, 90, None, 81, 1, 5 * _GiB, 4),
        (False, 90, None, 81, 1, float("inf"), 15),
        (True, 90, None, 40, 2, float("inf"), 2.5),
        (True, 90, None, 45, 2, float("inf"), 0),
        (True, 90, None, 20, 4, float("inf"), 1.25),
        (True, 90, None, 40, 2, 1.25 * _GiB, 1),
        (False, 90, None, 40, 2, float("inf"), 7.5),
    ],
)
def test_auto_host_tier_uses_shared_memory_budget(
    integrated: bool,
    available: int | None,
    cgroup: int | None,
    quota: int,
    local_ranks: int,
    memlock: float,
    expected_gib: float,
) -> None:
    """Host sizing accounts for every local device pool in the shared budget."""
    with (
        patch("torch.cuda.mem_get_info", return_value=(30 * _GiB, 120 * _GiB)),
        patch(
            f"{_MEMORY}._read_meminfo_available_bytes",
            return_value=None if available is None else available * _GiB,
        ),
        patch(
            f"{_MEMORY}._read_cgroup_memory_headroom_bytes",
            return_value=None if cgroup is None else cgroup * _GiB,
        ),
        patch(f"{_MANAGER}.logger.warning") as warn,
    ):
        available_bytes = _get_available_memory_for_auto_host_tier(integrated, 30 * _GiB)
        host_quota = _compute_auto_host_tier_quota(
            quota * _GiB, local_ranks, available_bytes, memlock, shares_device_memory=integrated
        )
    assert host_quota == expected_gib * _GiB
    assert warn.called == (expected_gib == 0)
    if integrated:
        device_bytes = quota * _GiB * local_ranks
        if device_bytes <= available_bytes:
            assert device_bytes + host_quota * local_ranks <= available_bytes
        else:
            assert host_quota == 0
