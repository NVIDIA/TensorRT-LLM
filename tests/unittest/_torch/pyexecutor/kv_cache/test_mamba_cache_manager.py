# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Python, Cpp, and V2 Mamba cache managers."""

__extra_import_path__ = ["../../modeling_v2/models/kimi_k3_vl/ops/ssm"]

import contextlib
import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar
from unittest.mock import MagicMock, Mock

import _kda_cells as kc
import pytest
import torch
from test_common.interface_checks import mock_target
from test_common.llm_request_stubs import make_llm_request_stub
from transformers import PretrainedConfig

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import PagePriorityCallback
    from tensorrt_llm.runtime.kv_cache_manager_v2 import TokenIdExt

from tensorrt_llm._torch import virtual_memory
from tensorrt_llm._torch.attention.backends.fp4_mla import (
    FP4_MLA_ATTENTION_BACKEND_ENV,
    FP4_MLA_TOKENS_PER_BLOCK,
)
from tensorrt_llm._torch.attention.backends.fp4_mla.cache_layout import (
    FP4_MLA_LATENT_REGION,
    MLA_HP_RING_REGION,
    Fp4MlaCacheLayout,
)
from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import (
    Fp4MlaKVCacheManagerV2,
    Fp4MlaV2CacheLayoutPolicy,
)
from tensorrt_llm._torch.attention.backends.fp4_mla.config import has_fp4_mla_cache_layout
from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
    Glm5NextCacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import (
    QSAIndexer,
    QSASpeculativeRecord,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import (
    MAMBA_CONV_ROLE,
    MAMBA_SSM_ROLE,
    AttentionLayerGroup,
    MambaLayerGroup,
    MapperKind,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.kimi_k3_cache_policy import KIMI_K3_FP8_KV_LAYERS_ENV
from tensorrt_llm._torch.model_config import KVCacheLayerSpec as ModelKVCacheLayerSpec
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.fla.cache_manager import (
    GDNCachedReplayState,
    GDNFlashInferRingReplayState,
    GDNLayerCache,
    GDNMtpReplayState,
    GDNReplayState,
    GDNVerifyMode,
    Qwen35HybridCacheManager,
    _use_flashinfer_ring_replay,
)
from tensorrt_llm._torch.modules.fla.cache_manager import (
    ReplayStateUpdateMetadata as GDNReplayStateUpdateMetadata,
)
from tensorrt_llm._torch.modules.fla.cache_manager import (
    _advance_replay_state as _advance_gdn_replay_state,
)
from tensorrt_llm._torch.modules.fla.cache_manager import (
    _advance_ring_start as _advance_gdn_ring_start,
)
from tensorrt_llm._torch.modules.fla.cached_replay import (
    fused_recurrent_gated_delta_rule_cached_replay_update,
)
from tensorrt_llm._torch.modules.fla.flashinfer_cached_replay import (
    FLASHINFER_REPLAY_RING_SIZE,
    flashinfer_cached_replay_update,
    is_flashinfer_cached_replay_available,
)
from tensorrt_llm._torch.modules.fla.inforward_snapshot import InforwardSnapshotEntry
from tensorrt_llm._torch.modules.fla.replay_promotion import promote_conv_and_advance_replay_triton
from tensorrt_llm._torch.modules.fla.replay_region import GDNReplayRegion
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    _KDA_BETA_CACHE_ALIGNMENT_BYTES,
    KDAIntermediateState,
    KDAReplayLayerCache,
    KDAReplayState,
    KimiK3HybridCacheManager,
    _kda_replay_layout,
)
from tensorrt_llm._torch.modules.kimi_kda.recurrent_region import RECURRENT_STATE_REGION
from tensorrt_llm._torch.modules.kimi_kda.replay_region import REPLAY_STATE_REGION, KDAReplayRegion
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    MIN_REPLAY_HISTORY_SIZE,
    Mamba2LayerCache,
    Mamba2State,
    NemotronHybridCacheManager,
    ReplayHistory,
    ReplayStateUpdateMetadata,
    _advance_replay_state,
)
from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.modules.mamba.replay_region import Mamba2ReplayRegion
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager
from tensorrt_llm._torch.pyexecutor._util import (
    KvCacheCreator,
    _create_kv_cache_manager,
    get_kv_cache_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.config_utils import (
    MambaKVCacheParams,
    extract_mamba_kv_cache_params,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import has_state_layers
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer
from tensorrt_llm._torch.pyexecutor.kv_cache.checkpoint import PeriodicCheckpoint
from tensorrt_llm._torch.pyexecutor.kv_cache.dkv import Dkv
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    PAGE_PRIORITY_DEFAULT,
    PAGE_PRIORITY_MIN,
    BlockReusePolicy,
    KVCacheLayerOwner,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerSpec as KVCacheStorageLayerSpec,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
    CppMambaHybridCacheManager,
    MambaCacheManager,
    MambaHybridCacheManagerV2,
    MambaLayerCache,
    MambaRole,
    MambaStateLayout,
    MixedMambaHybridCacheManager,
    PythonMambaCacheManager,
    _estimate_mamba_hybrid_cache_cost,
    _get_local_mamba_cache_layout,
    _get_mamba_hybrid_pool_size,
    _get_num_cuda_graph_padding_dummy_slots,
    _mamba_snapshot_rule_counts,
    _promote_mamba_state_triton,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    _resolve_base_geometry_from_source,
    _stack_state_views,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import (
    AllocationUnit,
    HandOff,
    Plane,
    Region,
    RegionLayer,
    RegionLayout,
    RegionLifeCycle,
    TensorPlane,
)
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import KVCacheV2LifeCycleDesc
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmRequestState,
    SamplingConfig,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager,
    CacheTypeCpp,
    DataType,
    KVCacheManager,
    ResourceManager,
    ResourceManagerType,
    SpeculativeAcceptance,
    SpeculativeAcceptancePhase,
    get_pp_layers,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker, MTPEagleWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm._torch.speculative.mtp import MTPWorker
from tensorrt_llm._torch.speculative.mtp_dynamic_tree import MTPEagleDynamicTreeWorker
from tensorrt_llm._torch.speculative.sa_worker import SAWorker
from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError, RestoreMode
from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.bindings.internal.batch_manager import LinearCacheType
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
from tensorrt_llm.llmapi.llm_args import (
    BlockReuseConfig,
    CacheTransceiverConfig,
    DFlashDecodingConfig,
    Eagle3DecodingConfig,
    KvCacheConfig,
    MambaStateConfig,
    MTPDecodingConfig,
    SADecodingConfig,
    SkipSoftmaxAttentionConfig,
    TorchLlmArgs,
)
from tensorrt_llm.llmapi.llm_utils import (
    _resolve_kv_cache_manager_v2_auto,
    _resolve_transceiver_runtime_auto,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    GPU_LEVEL,
    AttentionLayerConfig,
    AttnLifeCycle,
    BatchDesc,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheDesc,
    KVCacheManagerConfig,
    LayerId,
    ResourceBusyError,
    ReusePolicy,
    ReuseScope,
    SsmLayerConfig,
    _introspection,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManager as RuntimeKVCacheManager
from tensorrt_llm.sampling_params import SamplingParams

skip_no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_advance_replay_state_uses_checkpoint_predicate_and_skips_dummies():
    metadata = ReplayStateUpdateMetadata(
        prev_num_accepted_tokens=torch.tensor([11, 12, 13], dtype=torch.int32),
        cache_buf_idx=torch.tensor([0, 1, 1], dtype=torch.int32),
        replay_step_width=5,
        replay_history_size=16,
    )

    _advance_replay_state(
        metadata,
        replay_indices=torch.tensor([0, 1, 2], dtype=torch.int32),
        accepted_tokens=torch.tensor([2, 3, 4], dtype=torch.int32),
        is_dummy_request=torch.tensor([False, False, True]),
    )

    # Equality does not write a checkpoint; overflow does. Dummy slots do not
    # advance either piece of replay bookkeeping.
    assert metadata.prev_num_accepted_tokens.tolist() == [13, 3, 13]
    assert metadata.cache_buf_idx.tolist() == [0, 0, 1]


def test_cuda_graph_padding_dummy_slot_count_tracks_reachable_draft_lengths():
    assert _get_num_cuda_graph_padding_dummy_slots(None, 64) == 1

    static = MTPDecodingConfig(max_draft_len=4)
    assert _get_num_cuda_graph_padding_dummy_slots(static, 64) == 1

    gated = MTPDecodingConfig(
        max_draft_len=4,
        acceptance_rate_window_size=8,
        acceptance_rate_threshold=0.5,
    )
    assert _get_num_cuda_graph_padding_dummy_slots(gated, 64) == 2

    dynamic = MTPDecodingConfig(
        max_draft_len=4,
        draft_len_schedule={4: 4, 8: 2, 32: 1},
    )
    assert _get_num_cuda_graph_padding_dummy_slots(dynamic, 5) == 2
    assert _get_num_cuda_graph_padding_dummy_slots(dynamic, 32) == 3
    assert _get_num_cuda_graph_padding_dummy_slots(dynamic, 64) == 4

    repeated = MTPDecodingConfig(
        max_draft_len=4,
        draft_len_schedule={4: 4, 8: 4, 32: 2},
    )
    assert _get_num_cuda_graph_padding_dummy_slots(repeated, 64) == 3

    # A ragged verification graph pads with two dummies per draft length.
    confidence = SimpleNamespace(
        max_draft_len=4, max_total_draft_tokens=4, enable_confidence_scheduling=True
    )
    assert _get_num_cuda_graph_padding_dummy_slots(confidence, 64) == 2


def _hybrid_model_config():
    config = SimpleNamespace(
        architectures=["Qwen3_5MoeForCausalLM"],
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
    )
    return SimpleNamespace(
        pretrained_config=config,
        sparse_attention_config=None,
        spec_config=None,
        get_num_mamba_layers=lambda: 1,
        mapping=Mapping(),
    )


def _hybrid_cache_sizing_model_config(layer_types):
    config = SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        linear_key_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_value_heads=4,
        linear_num_key_heads=1,
        linear_value_head_dim=8,
        num_key_value_heads=2,
        num_attention_heads=4,
        hidden_size=32,
        torch_dtype=torch.float16,
    )
    return SimpleNamespace(pretrained_config=config, quant_config=None)


def test_mamba_kv_cache_params_separate_target_and_draft_masks():
    model_config = _hybrid_cache_sizing_model_config(
        [
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ]
    )
    params = extract_mamba_kv_cache_params(
        model_config.pretrained_config,
        spec_config=MTPDecodingConfig(max_draft_len=1),
    )

    assert params.mamba_layer_mask == [True, False, True, False]
    assert params.target_full_attention_layer_mask == [False, True, False, True]
    assert params.num_draft_layers == 1

    assert params.get_layer_masks() == (
        [True, False, True, False, False],
        [False, True, False, True, True],
    )
    assert params.get_layer_masks(use_separate_draft_kv_cache=True) == (
        [True, False, True, False],
        [False, True, False, True],
    )
    assert params.get_layer_masks(is_draft=True) == (
        [False, False, False, False, False],
        [False, False, False, False, True],
    )


def test_kimi_kda_cache_params_preserve_qkv_and_fp32_state_geometry() -> None:
    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        num_hidden_layers=4,
        linear_attn_config={
            "head_dim": 8,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3],
            "full_attn_layers": [2, 4],
        },
        dtype=torch.bfloat16,
    )

    params = extract_mamba_kv_cache_params(config)

    assert params.state_size == 8
    assert params.conv_kernel == 4
    assert params.num_heads == 4
    assert params.n_groups == 4
    assert params.head_dim == 8
    assert params.mamba_layer_mask == [True, False, True, False]
    assert params.target_full_attention_layer_mask == [
        False,
        True,
        False,
        True,
    ]
    assert params.num_mamba_layers == 2
    assert params.dtype is torch.bfloat16
    assert params.mamba_ssm_cache_dtype is torch.float32


def _kimi_kda_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        num_hidden_layers=4,
        linear_attn_config={
            "head_dim": 8,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3],
            "full_attn_layers": [2, 4],
        },
        dtype=torch.bfloat16,
    )


def test_kimi_kda_state_dtype_bf16_is_opt_in() -> None:
    """kv_cache_config.mamba_ssm_cache_dtype=bfloat16 reaches the state pool.

    The bf16 staging paths in the KDA mixer and the fused decode kernel are
    only reachable when the explicit request survives cache-param extraction.
    """
    params = extract_mamba_kv_cache_params(
        _kimi_kda_hf_config(),
        quant_config=SimpleNamespace(mamba_ssm_cache_dtype=torch.bfloat16),
    )

    assert params.mamba_ssm_cache_dtype is torch.bfloat16


def test_kimi_kda_state_dtype_rejects_unsupported_request() -> None:
    with pytest.raises(ValueError, match="float32 .default. or"):
        extract_mamba_kv_cache_params(
            _kimi_kda_hf_config(),
            quant_config=SimpleNamespace(mamba_ssm_cache_dtype=torch.float16),
        )


def _kimi_model_config() -> SimpleNamespace:
    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        vocab_size=163840,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        linear_attn_config={
            "head_dim": 8,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3],
            "full_attn_layers": [2, 4],
        },
        dtype=torch.bfloat16,
    )
    return SimpleNamespace(
        pretrained_config=config,
        mapping=Mapping(),
        quant_config=None,
        sparse_attention_config=None,
        spec_config=None,
        get_num_mamba_layers=lambda: 2,
    )


def _capture_kimi_v2_manager_ctor(
    monkeypatch: pytest.MonkeyPatch,
    spec_config=None,
    model_engine=None,
    kv_dtype: str = "auto",
) -> tuple[KimiK3HybridCacheManager, tuple, dict]:
    """Route a Kimi config through _create_kv_cache_manager with an explicit
    V2 manager and capture the constructed manager and base-class arguments."""
    captured: dict[str, object] = {}

    def _record_base_init(self: object, *args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", _record_base_init)

    model_config = _kimi_model_config()
    tokens_per_block = FP4_MLA_TOKENS_PER_BLOCK if kv_dtype == "nvfp4" else 64
    kv_cache_config = KvCacheConfig(
        dtype=kv_dtype, tokens_per_block=tokens_per_block, use_kv_cache_manager_v2=True
    )
    if kv_dtype == "nvfp4":
        model_config.quant_config = _fp4_kv_quant_config()
        model_config.attn_backend = "TRTLLM"
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    assert get_kv_cache_manager_cls(model_config, kv_cache_config) is KimiK3HybridCacheManager

    manager = _create_kv_cache_manager(
        model_engine=model_engine,
        kv_cache_manager_cls=KimiK3HybridCacheManager,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        kv_cache_config=kv_cache_config,
        tokens_per_block=tokens_per_block,
        max_seq_len=2048,
        max_batch_size=4,
        spec_config=spec_config,
        sparse_attention_config=None,
        max_num_tokens=256,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )
    assert isinstance(manager, KimiK3HybridCacheManager)
    return manager, captured["args"], captured["kwargs"]


def test_kimi_explicit_v2_manager_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    manager, args, kwargs = _capture_kimi_v2_manager_ctor(monkeypatch)
    assert args == ()
    assert isinstance(kwargs, dict)
    state_layout = kwargs["state_layout"]
    assert isinstance(state_layout, MambaStateLayout)
    assert state_layout.layer_mask == (True, False, True, False)
    assert state_layout.mamba_pp_layers == (0, 2)
    assert state_layout.conv_state_shape == (96, 3)
    assert state_layout.ssm_state_shape == (4, 8, 8)
    assert state_layout.conv_section_dims == (32, 32, 32)
    assert state_layout.conv_state_dtype == torch.bfloat16
    assert state_layout.ssm_state_dtype == torch.float32
    assert state_layout.global_n_groups == 4
    assert state_layout.n_groups_per_rank == 4
    assert kwargs["conv_state_layout"] == "q_k_v"
    assert kwargs["kv_cache_type"] == CacheTypeCpp.SELFKONLY
    assert kwargs["layer_mask"] == [False, True, False, True]
    assert kwargs["num_kv_heads"] == 1
    assert kwargs["head_dim"] == 40
    assert kwargs["max_num_tokens"] == 256
    assert kwargs["vocab_size"] == 163840
    assert manager._requested_num_spec is None


def _fp4_kv_quant_config() -> SimpleNamespace:
    return SimpleNamespace(
        quant_mode=SimpleNamespace(has_fp4_kv_cache=lambda: True, has_fp8_kv_cache=lambda: False),
        mamba_ssm_cache_dtype=torch.float32,
    )


def test_kimi_fp4_mla_routes_to_hybrid_v2_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model_config = _kimi_model_config()
    model_config.quant_config = _fp4_kv_quant_config()
    model_config.attn_backend = "TRTLLM"

    manager_cls = get_kv_cache_manager_cls(
        model_config,
        KvCacheConfig(
            dtype="nvfp4",
            tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
            use_kv_cache_manager_v2=True,
        ),
    )

    # The Kimi K3 hybrid V2 manager owns the KDA state, its replay caches,
    # and the FP4 MLA layout of the MLA layers.
    assert manager_cls is KimiK3HybridCacheManager


def test_kimi_fp4_mla_rejects_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model_config = _kimi_model_config()
    model_config.quant_config = _fp4_kv_quant_config()
    model_config.attn_backend = "TRTLLM"

    with pytest.raises(ValueError, match="use_kv_cache_manager_v2=True"):
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(
                dtype="nvfp4",
                tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
                use_kv_cache_manager_v2=False,
            ),
        )


def test_kimi_fp4_mla_rejects_block_reuse_with_kv_pool_rebalance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model_config = _kimi_model_config()
    model_config.quant_config = _fp4_kv_quant_config()
    model_config.attn_backend = "TRTLLM"

    # The FP4 MLA route keeps the hybrid V2 manager's reuse/rebalance check.
    with pytest.raises(ValueError, match="enable_kv_pool_rebalance"):
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(
                dtype="nvfp4",
                tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
                use_kv_cache_manager_v2=True,
                enable_block_reuse=True,
                enable_kv_pool_rebalance=True,
            ),
        )


@pytest.mark.parametrize(
    "runtime,expected",
    [("PYTHON", KimiK3HybridCacheManager), ("CPP", ValueError)],
    ids=["python_nixl", "cpp"],
)
def test_kimi_fp4_mla_disagg_routes_to_hybrid_v2_manager(
    monkeypatch: pytest.MonkeyPatch, runtime: str, expected
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model_config = _kimi_model_config()
    model_config.quant_config = _fp4_kv_quant_config()
    model_config.attn_backend = "TRTLLM"

    def select():
        return get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(
                dtype="nvfp4",
                tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
                use_kv_cache_manager_v2=True,
            ),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime=runtime
            ),
        )

    # Only the Python NIXL transceiver moves the composed FP4 MLA and KDA
    # roles; the hybrid V2 manager declares both.
    if expected is ValueError:
        with pytest.raises(ValueError, match="transceiver_runtime='PYTHON'"):
            select()
    else:
        assert select() is expected


def test_kimi_fp4_mla_manager_receives_model_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, kwargs = _capture_kimi_v2_manager_ctor(monkeypatch)

    # The FP4 MLA layout reads kv_lora_rank and the per-layer KV dtype policy
    # from the model config.
    assert kwargs["pretrained_config"].kv_lora_rank == 32


@pytest.mark.parametrize("kv_dtype", ["auto", "nvfp4"])
def test_kimi_explicit_v2_manager_enables_owned_kda_replay_policy(
    monkeypatch: pytest.MonkeyPatch,
    kv_dtype: str,
) -> None:
    spec_config = MTPDecodingConfig(max_draft_len=3)

    def _mock_kda_mtp_available() -> bool:
        return True

    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.kimi_kda._kda_kernels.is_kda_mtp_verify_available",
        _mock_kda_mtp_available,
    )

    mgr, _, kwargs = _capture_kimi_v2_manager_ctor(monkeypatch, spec_config, kv_dtype=kv_dtype)

    if kv_dtype == "nvfp4":
        # The FP4 MLA layout must not cost KDA its fused-verify replay caches.
        assert kwargs["dtype"] == DataType.NVFP4
        assert kwargs["tokens_per_block"] == FP4_MLA_TOKENS_PER_BLOCK
    assert "speculative_state" not in kwargs
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.spec_config = spec_config
    mgr._state_layout = SimpleNamespace(
        spec_config=spec_config,
        mamba_pp_layers=(),
        ssm_state_shape=(16, 128, 128),
        conv_state_shape=(16 * 128 * 3, 3),
    )
    mgr._speculative_state = mgr._initialize_spec_state()
    policy = mgr._kda_replay
    assert isinstance(policy, KDAReplayState)
    assert policy.num_speculative_tokens == spec_config.tokens_per_gen_step - 1
    assert kwargs["conv_state_layout"] == "q_k_v"
    assert mgr._requested_num_spec is None
    assert mgr._requested_draft_records is False


@pytest.mark.parametrize("backbone_asks", [True, False])
def test_kimi_explicit_v2_manager_kda_draft_records_follow_the_model(
    monkeypatch: pytest.MonkeyPatch,
    backbone_asks: bool,
) -> None:
    """The V2 manager asks for per-token KDA verify states only when
    the model's backbone sets ``kda_draft_records``."""
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.kimi_kda._kda_kernels.is_kda_mtp_verify_available",
        lambda: True,
    )
    backbone = SimpleNamespace(kda_draft_records=True) if backbone_asks else SimpleNamespace()
    model_engine = SimpleNamespace(
        model=SimpleNamespace(model=backbone),
        max_cuda_graph_batch_size=4,
        input_processor=MagicMock(spec=BaseMultimodalInputProcessor),
    )

    mgr, _, _ = _capture_kimi_v2_manager_ctor(
        monkeypatch, MTPDecodingConfig(max_draft_len=3), model_engine
    )

    assert mgr._requested_num_spec is None
    assert mgr._requested_draft_records is backbone_asks


@pytest.mark.parametrize("replay_enabled", [True, False])
def test_kimi_explicit_v2_manager_kda_mtp_replay_follows_the_model(
    monkeypatch: pytest.MonkeyPatch,
    replay_enabled: bool,
) -> None:
    """The V2 manager enables ``kda_mtp_replay`` only when ``uses_kda_mtp_replay`` allows it."""
    model_engine = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace()),
        max_cuda_graph_batch_size=4,
        input_processor=MagicMock(spec=BaseMultimodalInputProcessor),
    )

    def _stub_uses_kda_mtp_replay(model: object) -> bool:
        assert model is model_engine.model
        return replay_enabled

    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.kimi_kda.cache_manager.uses_kda_mtp_replay",
        _stub_uses_kda_mtp_replay,
    )

    mgr, _, _ = _capture_kimi_v2_manager_ctor(
        monkeypatch, MTPDecodingConfig(max_draft_len=3), model_engine
    )

    assert mgr._kda_mtp_replay is replay_enabled


def test_per_manager_cache_cost_resolves_mtp_replay_from_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_per_manager_cache_cost`` forwards ``model`` and each family resolves its own MTP
    replay mode from it during cost estimation."""
    import tensorrt_llm._torch.cute_dsl_utils as cute_dsl_utils
    import tensorrt_llm._torch.modules.fla.cache_manager as gdn_cache_manager
    import tensorrt_llm._torch.modules.kimi_kda._kda_kernels as kda_kernels
    import tensorrt_llm._utils as trtllm_utils

    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "1")
    monkeypatch.setattr(gdn_cache_manager, "get_sm_version", lambda: 100)
    monkeypatch.setattr(trtllm_utils, "get_sm_version", lambda: 100)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(kda_kernels, "kda_mtp_max_num_spec", lambda: 7)

    spec_config = MTPDecodingConfig(max_draft_len=2)
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    kv_cache_config = KvCacheConfig(enable_block_reuse=False)

    def _make_creator(model: object) -> KvCacheCreator:
        creator = object.__new__(KvCacheCreator)
        creator._model_engine = SimpleNamespace(model=model)
        creator._mapping = mapping
        creator._tokens_per_block = 32
        creator._max_seq_len = 128
        creator._max_batch_size = 2
        creator._gen_preemption_headroom = 0
        creator._max_num_tokens = 256
        creator._kv_cache_config = kv_cache_config
        creator._speculative_config = spec_config
        creator._is_disagg = False
        creator._disable_overlap_scheduler = False
        creator._should_unify_dflash_kv_cache = lambda: False
        return creator

    # GDN: model with eligible PyTorch GDN layers selects GDNMtpReplayState in the estimate.
    gdn_model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["Qwen3_5MoeForCausalLM"],
            hidden_size=1024,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=128,
            linear_conv_kernel_dim=4,
            linear_num_value_heads=8,
            linear_num_key_heads=4,
            linear_value_head_dim=128,
            torch_dtype=torch.bfloat16,
        ),
        quant_config=QuantConfig(mamba_ssm_cache_dtype="bfloat16"),
    )
    gdn_layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(gdn_layer)
    gdn_layer.fused_verify = False
    gdn_layer.norm = SimpleNamespace(fp8_scale=None)
    gdn_model = torch.nn.ModuleList([gdn_layer])
    plain_model = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    gdn_with_model = _make_creator(gdn_model)._per_manager_cache_cost(
        Qwen35HybridCacheManager, gdn_model_config
    )
    gdn_explicit = _make_creator(plain_model)._per_manager_cache_cost(
        Qwen35HybridCacheManager, gdn_model_config, gdn_mtp_replay=True
    )
    gdn_without_model = _make_creator(plain_model)._per_manager_cache_cost(
        Qwen35HybridCacheManager, gdn_model_config
    )
    assert gdn_with_model == gdn_explicit
    assert gdn_with_model != gdn_without_model

    # KDA: model with eligible PyTorch KDA layers selects KDA MTP replay in the estimate.
    from tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer import KimiKDALinearAttention

    kda_model_config = _kimi_model_config()
    kda_model_config.pretrained_config.linear_attn_config["head_dim"] = 128
    kda_model_config.pretrained_config.linear_attn_config["num_heads"] = 6
    kda_layer = KimiKDALinearAttention.__new__(KimiKDALinearAttention)
    torch.nn.Module.__init__(kda_layer)
    kda_layer.conv_size = 4
    kda_layer.gate_lower_bound = -5.0
    kda_model = torch.nn.ModuleList([kda_layer])

    kda_with_model = _make_creator(kda_model)._per_manager_cache_cost(
        KimiK3HybridCacheManager, kda_model_config
    )
    kda_explicit = _make_creator(plain_model)._per_manager_cache_cost(
        KimiK3HybridCacheManager, kda_model_config, kda_mtp_replay=True
    )
    kda_without_model = _make_creator(plain_model)._per_manager_cache_cost(
        KimiK3HybridCacheManager, kda_model_config
    )
    assert kda_with_model == kda_explicit
    assert kda_with_model != kda_without_model


@pytest.mark.parametrize("backbone_asks", [True, False])
def test_kimi_kda_draft_records_reach_the_cost_estimate(
    monkeypatch: pytest.MonkeyPatch, backbone_asks: bool
) -> None:
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", lambda: 7)
    model = torch.nn.Module()
    model.model = SimpleNamespace(kda_draft_records=backbone_asks)
    model.model_config = _kimi_model_config()
    model.model_config.pretrained_config.linear_attn_config["head_dim"] = 128
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(model=model)
    creator._kv_cache_manager_cls = KimiK3HybridCacheManager
    creator._speculative_config = MTPDecodingConfig(max_draft_len=3)
    creator._kv_cache_config = KvCacheConfig(max_attention_window=[128])
    creator._mapping = Mapping()
    creator._max_seq_len = creator._max_num_tokens = 128
    creator._max_batch_size = 2
    creator._tokens_per_block = 32
    creator._is_disagg = creator._disable_overlap_scheduler = False
    creator._should_unify_dflash_kv_cache = lambda: False
    creator._should_create_separate_draft_kv_cache = lambda: False
    creator._get_draft_cache_cost = lambda *args, **kwargs: None

    manager = KimiK3HybridCacheManager
    expected = creator._per_manager_cache_cost(
        manager, model.model_config, kda_draft_records=backbone_asks
    )
    other = creator._per_manager_cache_cost(
        manager, model.model_config, kda_draft_records=not backbone_asks
    )
    assert expected.intercept != other.intercept
    assert creator._get_kv_size_per_token(include_cross=False) == expected
    draft_cost = MagicMock(return_value=expected)
    monkeypatch.setattr(creator, "_get_draft_cache_cost", draft_cost)
    assert creator._get_target_and_draft_cache_costs() == (expected, expected)

    estimate = MagicMock(return_value=(1, 0))
    monkeypatch.setattr(manager, "get_cache_size_per_token", estimate)
    creator._per_manager_cache_cost(manager, model.model_config, is_draft=True)
    assert estimate.call_args.kwargs["model"] is None
    assert "kda_draft_records" not in estimate.call_args.kwargs


@pytest.mark.parametrize("max_draft_len, replay_enabled", [(7, True), (8, False)])
def test_kimi_kda_replay_respects_fused_verify_draft_limit(
    monkeypatch: pytest.MonkeyPatch, max_draft_len: int, replay_enabled: bool
) -> None:
    """Draft lengths beyond the fused KDA verify kernel's limit keep the
    legacy intermediate buffers (sequential FLA verify) instead of
    allocating replay caches the kernel would reject."""
    kda_kernels = "tensorrt_llm._torch.modules.kimi_kda._kda_kernels"
    monkeypatch.setattr(f"{kda_kernels}.is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(f"{kda_kernels}.kda_mtp_max_num_spec", lambda: 7)
    spec_config = MTPDecodingConfig(max_draft_len=max_draft_len)

    mgr, _, _ = _capture_kimi_v2_manager_ctor(monkeypatch, spec_config)

    assert mgr._requested_num_spec is None
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.spec_config = spec_config
    mgr._state_layout = SimpleNamespace(
        spec_config=spec_config,
        mamba_pp_layers=(),
        ssm_state_shape=(16, 128, 128),
        conv_state_shape=(16 * 128 * 3, 3),
    )
    state = mgr._initialize_spec_state()
    assert isinstance(state, KDAReplayState) is replay_enabled
    if isinstance(state, KDAReplayState):
        assert state.num_speculative_tokens == max_draft_len


def test_kda_mtp_max_num_spec_fits_the_kernel_chunk() -> None:
    pytest.importorskip("cutlass")
    from tensorrt_llm._torch.attention.kernels.blackwell.kimi_k3_kda.kda_mtp_decode import T_PAD
    from tensorrt_llm._torch.modules.kimi_kda._kda_kernels import kda_mtp_max_num_spec

    max_num_spec = kda_mtp_max_num_spec()
    # A verify chunk holds up to max_num_spec replayed drafts plus 1 + max_num_spec new tokens.
    assert max_num_spec == 7
    assert 2 * max_num_spec + 1 <= T_PAD


def test_kimi_explicit_v2_manager_uses_qkv_convolution_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TRTLLM-15216: the factory passes KDA conv-state layout explicitly.

    ``model_type`` is not a substitute: the V2 manager rejects it so a caller
    cannot silently retain the default ``x_b_c`` layout.
    """
    _, _, kwargs = _capture_kimi_v2_manager_ctor(monkeypatch)
    assert kwargs["conv_state_layout"] == "q_k_v"
    assert "model_type" not in kwargs


@pytest.mark.post_merge
def test_kimi_v1_manager_receives_model_identity_for_replay_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V1 resolves Kimi replay and its Q/K/V layout inside the constructor."""
    captured: dict[str, object] = {}

    class RecordingV1Manager(CppMambaHybridCacheManager):
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    model_config = _kimi_model_config()
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.kimi_kda._kda_kernels.is_kda_mtp_verify_available",
        lambda: True,
    )
    _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=RecordingV1Manager,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=64,
        max_seq_len=2048,
        max_batch_size=4,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        sparse_attention_config=None,
        max_num_tokens=256,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )
    kwargs = captured["kwargs"]
    # The MLA layers keep one key-only head of the latent and RoPE widths (32 + 8).
    assert captured["args"] == ()
    assert kwargs["kv_cache_type"] == CacheTypeCpp.SELFKONLY
    assert kwargs["num_kv_heads"] == 1
    assert kwargs["head_dim"] == 40
    assert "vocab_size" not in kwargs
    assert kwargs["model_type"] == "kimi_linear"
    assert "conv_state_layout" not in kwargs
    assert "kda_replay_num_spec" not in kwargs


def test_v2_manager_rejects_model_type_kwarg() -> None:
    """MambaHybridCacheManagerV2 must fail loudly when handed the V1 managers'
    `model_type` instead of `conv_state_layout` — silently absorbing it into
    **kwargs is how the TRTLLM-15216 wrong-layout bug went unnoticed."""
    with pytest.raises(TypeError, match="conv_state_layout"):
        MambaHybridCacheManagerV2(
            mamba_params=MambaKVCacheParams(
                state_size=16,
                conv_kernel=4,
                num_heads=8,
                n_groups=1,
                head_dim=16,
                mamba_layer_mask=[True, True],
                target_full_attention_layer_mask=[False, False],
                num_mamba_layers=2,
                num_draft_layers=0,
                dtype=torch.float16,
                mamba_ssm_cache_dtype=torch.float16,
            ),
            kv_cache_config=KvCacheConfig(),
            kv_cache_type=CacheTypeCpp.SELF,
            num_kv_heads=1,
            head_dim=16,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
            model_type="qwen3_next",
        )


@pytest.mark.parametrize(
    "fused_verify, fp8_out, expected",
    [(False, False, True), (True, False, True), (False, True, True), (True, True, False)],
    ids=["plain", "fused_bf16_out", "fp8_out_unfused", "fused_fp8_out"],
)
def test_gdn_mtp_replay_leaves_the_fused_fp8_verify_alone(fused_verify, fp8_out, expected):
    """GDN layers of the PyTorch mixer can use GDN MTP replay unless they verify with the fused
    kernels into an FP8 out_proj input, which keep the cached replay history."""
    from tensorrt_llm._torch.modules.fla.cache_manager import uses_gdn_mtp_replay

    layers = []
    for _ in range(2):
        gdn = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
        torch.nn.Module.__init__(gdn)
        gdn.fused_verify = fused_verify
        gdn.norm = SimpleNamespace(fp8_scale=torch.tensor(0.5) if fp8_out else None)
        layers.append(gdn)
    assert uses_gdn_mtp_replay(torch.nn.ModuleList(layers)) is expected
    assert uses_gdn_mtp_replay(torch.nn.ModuleList([torch.nn.Linear(2, 2)])) is False


@pytest.mark.parametrize(
    ("use_v2", "enable_block_reuse", "expected"),
    [
        (True, False, Qwen35HybridCacheManager),
        (True, True, Qwen35HybridCacheManager),
        pytest.param(False, True, CppMambaHybridCacheManager, marks=pytest.mark.post_merge),
        pytest.param("auto", True, CppMambaHybridCacheManager, marks=pytest.mark.post_merge),
    ],
)
def test_hybrid_cache_manager_factory_honors_v2_setting(
    monkeypatch, use_v2, enable_block_reuse, expected
):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=enable_block_reuse,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
        use_kv_cache_manager_v2=use_v2,
    )

    assert get_kv_cache_manager_cls(_hybrid_model_config(), kv_cache_config) is expected


@pytest.mark.parametrize("enable_block_reuse", [False, True])
def test_hybrid_cache_manager_factory_rejects_confidence_scheduling_on_v1(
    monkeypatch, enable_block_reuse
):
    """Only the V2 hybrid managers hold state for a ragged graph's second padding dummy."""
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model_config = _kimi_model_config()
    model_config.spec_config = SimpleNamespace(enable_confidence_scheduling=True)

    with pytest.raises(ValueError, match="confidence scheduling.*use_kv_cache_manager_v2=True"):
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(enable_block_reuse=enable_block_reuse, use_kv_cache_manager_v2=False),
        )

    v2_config = KvCacheConfig(use_kv_cache_manager_v2=True)
    assert get_kv_cache_manager_cls(model_config, v2_config) is KimiK3HybridCacheManager


@pytest.mark.parametrize(
    ("use_v2", "num_mamba_layers", "variable_geometry", "expected"),
    [
        (True, 1, False, Qwen35HybridCacheManager),
        pytest.param(False, 1, False, CppMambaHybridCacheManager, marks=pytest.mark.post_merge),
        (True, 0, False, KVCacheManagerV2),
        pytest.param(False, 0, False, KVCacheManager, marks=pytest.mark.post_merge),
        (False, 0, True, KVCacheManagerV2),
    ],
)
def test_skip_softmax_hybrid_follows_the_dense_manager_routing(
    monkeypatch, use_v2, num_mamba_layers, variable_geometry, expected
):
    """Skip Softmax changes only attention kernels, not the cache manager."""
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model_config = _hybrid_model_config()
    model_config.get_num_mamba_layers = lambda: num_mamba_layers
    # The stub config carries no state geometry for the model's declaration to read.
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.declares_recurrent_state", lambda config: True
    )
    if variable_geometry:
        model_config.kv_cache_layer_specs = tuple(
            ModelKVCacheLayerSpec(head_dim=head_dim, num_kv_heads=2, num_q_heads=8)
            for head_dim in (256, 512)
        )
    model_config.sparse_attention_config = SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0)
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=use_v2)

    assert get_kv_cache_manager_cls(model_config, kv_cache_config) is expected


@pytest.mark.parametrize("use_v2", [True, pytest.param(False, marks=pytest.mark.post_merge)])
def test_qwen3_gdn_replay_supports_cpp_and_v2_managers(
    monkeypatch: pytest.MonkeyPatch, use_v2: bool
) -> None:
    """GDN replay uses C++ V1 directly and V2 through state descriptors."""
    captured_cpp = {}
    captured_mixed = {}
    captured_v2 = {}

    class RecordingCppManager(CppMambaHybridCacheManager):
        def __init__(self, *args, **kwargs):
            captured_cpp.update(kwargs)

    class RecordingMixedManager(MixedMambaHybridCacheManager):
        def __init__(self, *args, **kwargs):
            captured_mixed.update(kwargs)

    class RecordingV2Manager(Qwen35HybridCacheManager):
        pass

    monkeypatch.setattr(
        MambaHybridCacheManagerV2,
        "__init__",
        lambda self, *args, **kwargs: captured_v2.update(kwargs),
    )

    pretrained_config = SimpleNamespace(
        architectures=["Qwen3_5MoeForCausalLM"],
        vocab_size=151936,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_value_heads=4,
        linear_num_key_heads=1,
        linear_value_head_dim=8,
    )
    model_config = SimpleNamespace(
        pretrained_config=pretrained_config,
        quant_config=None,
    )
    # A model whose GDN layer verifies drafts with the fused kernels.
    gdn = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    gdn.fused_verify = True
    gdn.norm = SimpleNamespace(fp8_scale=None)  # BF16 out_proj input
    model_engine = SimpleNamespace(
        model=torch.nn.ModuleList([gdn]),
        attn_runtime_features=SimpleNamespace(chunked_prefill=False),
        max_cuda_graph_batch_size=None,
        input_processor=MagicMock(spec=BaseMultimodalInputProcessor),
    )
    mamba_params = MambaKVCacheParams(
        state_size=8,
        conv_kernel=4,
        num_heads=4,
        n_groups=1,
        head_dim=8,
        mamba_layer_mask=[True, False],
        target_full_attention_layer_mask=[False, True],
        num_mamba_layers=1,
        num_draft_layers=1,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.bfloat16,
    )
    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "1")
    monkeypatch.setattr("tensorrt_llm._torch.modules.fla.cache_manager.get_sm_version", lambda: 90)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.extract_mamba_kv_cache_params",
        lambda *args, **kwargs: mamba_params,
    )
    info_log = MagicMock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.logger.info",
        info_log,
    )

    common_kwargs = dict(
        model_engine=model_engine,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        tokens_per_block=32,
        max_seq_len=2048,
        # Cover the batch size at which upstream selects partitioned replay.
        max_batch_size=16,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        sparse_attention_config=None,
        max_num_tokens=256,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )
    if not use_v2:
        _create_kv_cache_manager(
            kv_cache_manager_cls=RecordingCppManager,
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=False),
            **common_kwargs,
        )
        _create_kv_cache_manager(
            kv_cache_manager_cls=RecordingMixedManager,
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=False),
            **common_kwargs,
        )
        assert captured_cpp["use_replay_state_update"] is None
        assert captured_cpp["gdn_fused_verify"] is True
        assert "gdn_fused_verify" not in captured_mixed
        assert "gdn_mtp_replay" not in captured_cpp
        assert captured_cpp["model_type"] == "qwen3_next"
        assert captured_cpp["max_num_tokens"] == 256
        assert "vocab_size" not in captured_cpp
        assert "vocab_size" not in captured_mixed
        assert captured_mixed["use_replay_state_update"] is None
        assert captured_mixed["model_type"] == "qwen3_next"
        assert captured_mixed["max_num_tokens"] == 256
        assert "pretrained_config" not in captured_cpp
        assert "pretrained_config" not in captured_mixed
        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy import (
            _resolve_legacy_replay_options,
        )

        for manager_cls, enabled in ((RecordingCppManager, True), (RecordingMixedManager, False)):
            assert _resolve_legacy_replay_options(
                manager_cls,
                "qwen3_next",
                common_kwargs["spec_config"],
                torch.bfloat16,
                False,
                None,
            ) == ("qwen3_next", enabled, None)
        fallback_logs = [str(call.args[0]) for call in info_log.call_args_list]
        assert any("RecordingMixedManager was selected" in log for log in fallback_logs)
        return

    mgr_v2 = _create_kv_cache_manager(
        kv_cache_manager_cls=RecordingV2Manager,
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
        **common_kwargs,
    )

    assert isinstance(mgr_v2, Qwen35HybridCacheManager)
    assert mgr_v2.gdn_fused_verify is True
    assert mgr_v2.gdn_mtp_replay is True
    assert mgr_v2._requested_replay is None
    assert "speculative_state" not in captured_v2
    mgr_v2.spec_config = common_kwargs["spec_config"]
    mgr_v2.ssm_state_dtype = torch.bfloat16
    mgr_v2.local_num_mamba_layers = 0
    mgr_v2._state_layout = SimpleNamespace(
        spec_config=mgr_v2.spec_config,
        mamba_pp_layers=(),
        n_groups_per_rank=1,
        ssm_state_shape=(4, 8, 8),
    )
    mgr_v2._speculative_state = mgr_v2._initialize_spec_state()
    assert isinstance(mgr_v2._speculative_state, GDNReplayState)
    assert captured_v2["max_num_tokens"] == 256
    assert captured_v2["vocab_size"] == pretrained_config.vocab_size
    assert captured_v2["pretrained_config"] is pretrained_config
    assert "model_type" not in captured_v2
    assert captured_v2["conv_state_layout"] == "q_k_v"
    fallback_logs = [str(call.args[0]) for call in info_log.call_args_list]
    assert not any("RecordingV2Manager was selected" in log for log in fallback_logs)


def _capture_nemotron_manager_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    manager_cls: type,
    *,
    nested_vocab_size: bool = False,
    quant_config: QuantConfig | None = None,
    ssm_cache_dtype: torch.dtype = torch.bfloat16,
) -> tuple[SimpleNamespace, object, dict[str, object]]:
    """Build ``manager_cls`` for a Nemotron-H config and return the config, the manager and the
    keyword arguments passed to the base constructor (V2) or manager constructor (V1)."""
    captured = {}

    if issubclass(manager_cls, MambaHybridCacheManagerV2):
        monkeypatch.setattr(
            MambaHybridCacheManagerV2,
            "__init__",
            lambda self, *args, **kwargs: captured.update(kwargs),
        )
        target_cls = manager_cls
    else:

        class RecordingManager(manager_cls):
            def __init__(self, *args, **kwargs):
                captured.update(kwargs)

        target_cls = RecordingManager

    config = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        hybrid_override_pattern="M*",
        ssm_state_size=8,
        conv_kernel=4,
        mamba_num_heads=4,
        n_groups=1,
        mamba_head_dim=8,
        vocab_size=131072,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
    )
    if nested_vocab_size:
        config.llm_config = SimpleNamespace(vocab_size=config.vocab_size)
        config.vocab_size = None
    if not issubclass(manager_cls, MambaHybridCacheManagerV2):
        mamba_params = MambaKVCacheParams(
            state_size=8,
            conv_kernel=4,
            num_heads=4,
            n_groups=1,
            head_dim=8,
            mamba_layer_mask=[True, False],
            target_full_attention_layer_mask=[False, True],
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=ssm_cache_dtype,
        )
        monkeypatch.setattr(
            "tensorrt_llm._torch.pyexecutor._util.extract_mamba_kv_cache_params",
            lambda *args, **kwargs: mamba_params,
        )
    manager = _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=target_cls,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=32,
        max_seq_len=2048,
        max_batch_size=4,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=256,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=SimpleNamespace(pretrained_config=config, quant_config=quant_config),
        dtype=torch.bfloat16,
        is_draft=False,
    )
    return config, manager, captured


_NEMOTRON_MANAGER_CLASSES = [
    pytest.param(CppMambaHybridCacheManager, marks=pytest.mark.post_merge),
    pytest.param(MixedMambaHybridCacheManager, marks=pytest.mark.post_merge),
    NemotronHybridCacheManager,
]


@pytest.mark.parametrize("manager_cls", _NEMOTRON_MANAGER_CLASSES)
@pytest.mark.parametrize("nested_vocab_size", [False, True])
def test_nemotron_factory_passes_vocab_size_only_to_v2(monkeypatch, manager_cls, nested_vocab_size):
    config, manager, captured = _capture_nemotron_manager_kwargs(
        monkeypatch, manager_cls, nested_vocab_size=nested_vocab_size
    )

    if manager_cls is NemotronHybridCacheManager:
        assert isinstance(manager, NemotronHybridCacheManager)
        assert manager._mamba_ssm_stochastic_rounding is False
        assert captured["state_layout"].ssm_state_dtype == torch.bfloat16
        assert captured["vocab_size"] == 131072
        # The manager tells its draft layers apart by the model's layer count.
        assert captured["pretrained_config"] is config
    else:
        assert captured["mamba_ssm_stochastic_rounding"] is False
        assert "vocab_size" not in captured
        assert "pretrained_config" not in captured


@pytest.mark.parametrize("manager_cls", _NEMOTRON_MANAGER_CLASSES)
def test_nemotron_factory_keeps_rounding_seeds_on_an_fp16_ssm_cache(monkeypatch, manager_cls):
    _, manager, captured = _capture_nemotron_manager_kwargs(
        monkeypatch,
        manager_cls,
        quant_config=QuantConfig(
            mamba_ssm_cache_dtype="float16", mamba_ssm_stochastic_rounding=True
        ),
        ssm_cache_dtype=torch.float16,
    )

    if manager_cls is NemotronHybridCacheManager:
        assert isinstance(manager, NemotronHybridCacheManager)
        assert manager._mamba_ssm_stochastic_rounding is True
        assert captured["state_layout"].ssm_state_dtype == torch.float16
    else:
        assert captured["mamba_ssm_stochastic_rounding"] is True


def test_hybrid_cache_manager_factory_rejects_cpp_preference_with_explicit_v2(
    monkeypatch,
):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.setenv("TLLM_MAMBA_MANAGER_PREFERENCE", "CPP")

    with pytest.raises(ValueError, match="conflicts with explicit"):
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                enable_block_reuse=True,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
                use_kv_cache_manager_v2=True,
            ),
        )


@pytest.mark.post_merge
def test_hybrid_cache_manager_factory_v2_preference_does_not_select_v2(
    monkeypatch,
):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.setenv("TLLM_MAMBA_MANAGER_PREFERENCE", "V2")

    assert (
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
                use_kv_cache_manager_v2=False,
            ),
        )
        is CppMambaHybridCacheManager
    )


@pytest.mark.parametrize(
    ("field", "offsets"),
    [
        ("additional_snapshot_offsets_from_start", [128]),
        ("additional_snapshot_offsets_from_end", [0]),
    ],
)
def test_hybrid_cache_manager_factory_requires_v2_for_explicit_snapshots(
    monkeypatch,
    field,
    offsets,
):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    kv_cache_config = KvCacheConfig(
        enable_block_reuse=False,
        mamba_state_config=MambaStateConfig(**{field: offsets}),
        use_kv_cache_manager_v2="auto",
    )
    llm_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=kv_cache_config,
    )

    assert _resolve_kv_cache_manager_v2_auto(llm_args) is False
    assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is False
    with pytest.raises(ValueError, match="use_kv_cache_manager_v2=True"):
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            llm_args.kv_cache_config,
        )


@pytest.mark.parametrize("backend", ["NIXL", "DEFAULT"])
def test_hybrid_cache_manager_factory_routes_explicit_v2_disagg(monkeypatch, backend):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    for env_var in (
        "TRTLLM_USE_NIXL_KVCACHE",
        "TRTLLM_USE_UCX_KVCACHE",
        "TRTLLM_USE_MOONCAKE_KVCACHE",
        "TRTLLM_USE_MPI_KVCACHE",
    ):
        monkeypatch.delenv(env_var, raising=False)
    assert (
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
                use_kv_cache_manager_v2=True,
            ),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend=backend, transceiver_runtime="PYTHON"
            ),
        )
        is Qwen35HybridCacheManager
    )


def test_hybrid_cache_manager_factory_rejects_python_v1_disagg_reuse(monkeypatch):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    with pytest.raises(ValueError, match="requires use_kv_cache_manager_v2=True"):
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                enable_block_reuse=True,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
                use_kv_cache_manager_v2=False,
            ),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL",
                transceiver_runtime="PYTHON",
            ),
        )


@pytest.mark.parametrize(
    ("backend", "runtime", "backend_env"),
    [
        ("DEFAULT", "PYTHON", "TRTLLM_USE_UCX_KVCACHE"),
        ("UCX", "PYTHON", None),
        ("NIXL", "auto", None),
        ("NIXL", None, None),
        ("NIXL", "CPP", None),
        ("UCX", None, None),
    ],
)
def test_hybrid_cache_manager_factory_rejects_unsupported_v2_disagg_route(
    monkeypatch, backend, runtime, backend_env
):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    for env_var in (
        "TRTLLM_USE_NIXL_KVCACHE",
        "TRTLLM_USE_UCX_KVCACHE",
        "TRTLLM_USE_MOONCAKE_KVCACHE",
        "TRTLLM_USE_MPI_KVCACHE",
    ):
        monkeypatch.delenv(env_var, raising=False)
    if backend_env is not None:
        monkeypatch.setenv(backend_env, "1")

    with pytest.raises(ValueError, match="requires transceiver_runtime='PYTHON'"):
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
                use_kv_cache_manager_v2=True,
            ),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend=backend, transceiver_runtime=runtime
            ),
        )


@pytest.mark.post_merge
@pytest.mark.parametrize(
    ("env_name", "env_value", "expected_error"),
    [
        (
            "TLLM_MAMBA_MANAGER_PREFERENCE",
            "MIXED",
            "does not support block reuse",
        ),
        (
            "TRTLLM_USE_PY_MAMBA",
            "1",
            "does not support block reuse",
        ),
    ],
)
def test_hybrid_cache_manager_factory_rejects_mixed_override_with_reuse(
    monkeypatch, env_name, env_value, expected_error
):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    monkeypatch.setenv(env_name, env_value)

    with pytest.raises(ValueError, match=expected_error):
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                enable_block_reuse=True,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
                use_kv_cache_manager_v2=False,
            ),
        )


@pytest.mark.post_merge
@pytest.mark.parametrize("use_v2", [False, "auto"])
def test_hybrid_cache_manager_factory_keeps_v1_disagg_route(monkeypatch, use_v2):
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    assert (
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                enable_block_reuse=False,
                use_kv_cache_manager_v2=use_v2,
            ),
            is_disagg=True,
        )
        is CppMambaHybridCacheManager
    )
    assert (
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            KvCacheConfig(
                enable_block_reuse=False,
                use_kv_cache_manager_v2=use_v2,
            ),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
        )
        is MixedMambaHybridCacheManager
    )


def test_hybrid_models_prefer_v2_and_python_transceiver(monkeypatch):
    from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM
    from tensorrt_llm._torch.models.modeling_nemotron_h_multimodal import NemotronHMultimodalModel
    from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen3_5VLModel
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM

    for env_var in (
        "TRTLLM_USE_NIXL_KVCACHE",
        "TRTLLM_USE_UCX_KVCACHE",
        "TRTLLM_USE_MOONCAKE_KVCACHE",
        "TRTLLM_USE_MPI_KVCACHE",
    ):
        monkeypatch.delenv(env_var, raising=False)

    for model_cls in (
        NemotronHForCausalLM,
        Qwen3NextForCausalLM,
        Qwen3_5VLModel,
        NemotronHMultimodalModel,
    ):
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="DEFAULT", transceiver_runtime="auto"
            ),
        )
        _resolve_transceiver_runtime_auto(llm_args, model_cls)
        _resolve_kv_cache_manager_v2_auto(llm_args, model_cls)
        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is True
        assert llm_args.cache_transceiver_config.transceiver_runtime == "PYTHON"


@pytest.mark.parametrize(
    ("replay_env", "manager_setting", "expected_v2"),
    [
        (None, "auto", True),
        ("1", "auto", True),
        ("0", "auto", True),
        (None, True, True),
        pytest.param(None, False, False, marks=pytest.mark.post_merge),
    ],
)
def test_qwen3_gdn_replay_uses_v2_preference(
    monkeypatch,
    replay_env,
    manager_setting,
    expected_v2,
):
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM

    if replay_env is None:
        monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", replay_env)

    llm_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=manager_setting,
        ),
        speculative_config=MTPDecodingConfig(max_draft_len=3),
    )
    _resolve_kv_cache_manager_v2_auto(
        llm_args,
        Qwen3NextForCausalLM,
    )

    assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is expected_v2
    expected_manager = Qwen35HybridCacheManager if expected_v2 else CppMambaHybridCacheManager
    assert (
        get_kv_cache_manager_cls(
            _hybrid_model_config(),
            llm_args.kv_cache_config,
        )
        is expected_manager
    )


@pytest.mark.post_merge
def test_kimi_without_v2_preference_uses_mixed_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kimi K3 uses separate KV and recurrent-state pools for SA decoding."""
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM

    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    llm_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            tokens_per_block=64,
            use_kv_cache_manager_v2="auto",
        ),
    )
    resolved = _resolve_kv_cache_manager_v2_auto(llm_args, KimiLinearForCausalLM)

    assert resolved is False
    assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is False
    assert llm_args.kv_cache_config.enable_block_reuse is False
    assert llm_args.kv_cache_config.tokens_per_block == 64
    assert (
        get_kv_cache_manager_cls(_kimi_model_config(), llm_args.kv_cache_config)
        is MixedMambaHybridCacheManager
    )


def test_kimi_preferred_transceiver_runtime() -> None:
    """K3 must resolve transceiver_runtime='auto' to the Python transceiver:
    only KvCacheTransceiverV2 can move the KDA recurrent state."""
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM

    assert KimiLinearForCausalLM.get_preferred_transceiver_runtime() == "PYTHON"


@pytest.mark.parametrize(
    "cache_transceiver_config",
    [
        None,
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="auto"),
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="CPP"),
        CacheTransceiverConfig(backend="UCX", transceiver_runtime="CPP"),
        CacheTransceiverConfig(backend="UCX", transceiver_runtime="PYTHON"),
    ],
    ids=["no_config", "auto_unresolved", "explicit_cpp", "ucx_cpp", "ucx_python"],
)
def test_kimi_disagg_rejects_non_python_transceiver_route(
    monkeypatch: pytest.MonkeyPatch, cache_transceiver_config
) -> None:
    """Any K3 disagg route that does not reach the Python NIXL transceiver
    must fail loudly instead of returning a manager the C++ transceiver
    would drive without KDA state transfer (silent wrong results). The
    'auto_unresolved' case covers paths that skip model-default resolution,
    where 'auto' falls back to the C++ runtime."""
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    with pytest.raises(ValueError, match="Kimi K3 disaggregated serving requires"):
        get_kv_cache_manager_cls(
            _kimi_model_config(),
            KvCacheConfig(enable_block_reuse=False),
            is_disagg=True,
            cache_transceiver_config=cache_transceiver_config,
        )


def test_kimi_disagg_defaults_use_v2_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kimi's default V2 manager supports the resolved Python NIXL route."""
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM

    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    llm_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(enable_block_reuse=False, tokens_per_block=64),
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL", transceiver_runtime="auto"),
    )
    _resolve_transceiver_runtime_auto(llm_args, KimiLinearForCausalLM)
    _resolve_kv_cache_manager_v2_auto(llm_args, KimiLinearForCausalLM)

    assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is True
    assert llm_args.cache_transceiver_config.transceiver_runtime == "PYTHON"
    assert (
        get_kv_cache_manager_cls(
            _kimi_model_config(),
            llm_args.kv_cache_config,
            is_disagg=True,
            cache_transceiver_config=llm_args.cache_transceiver_config,
        )
        is KimiK3HybridCacheManager
    )


@pytest.mark.post_merge
def test_kimi_disagg_explicit_v1_python_nixl_routes_to_mixed_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)

    assert (
        get_kv_cache_manager_cls(
            _kimi_model_config(),
            KvCacheConfig(
                enable_block_reuse=False,
                use_kv_cache_manager_v2=False,
            ),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
        )
        is MixedMambaHybridCacheManager
    )


def test_v2_disagg_slice_skips_state_index_on_mamba_free_pp_rank():
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    manager.local_num_mamba_layers = 0
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._kv_cache_manager = manager
    transceiver._reuse_adapter = SimpleNamespace(tokens_per_block=32)
    transceiver._page_table = SimpleNamespace(layer_groups=[])
    request = _make_v2_prompt_request(123, [])

    chunk = transceiver._create_chunk(request)

    # No mamba layer group → no STATE entries in block_ids
    assert all(ids.size == 0 for ids in chunk.block_ids_per_layer_groups)


def test_v2_disagg_gen_init_with_local_mamba_layers_reports_no_local_cached_tokens():
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    manager.local_num_mamba_layers = 1
    # The incoming recurrent state replaces the whole local slot, so nothing survives as a hit.
    assert manager._disagg_transfer_overwrites_whole_cached_prefix()


def test_v2_disagg_gen_init_without_local_mamba_layers_keeps_complete_blocks():
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    manager.local_num_mamba_layers = 0
    assert not manager._disagg_transfer_overwrites_whole_cached_prefix()


def test_v2_disagg_slice_reads_active_state_slot_without_refreshing_batch_mask() -> None:
    from tensorrt_llm._torch.disaggregation.resource.page import CacheKind

    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    manager.impl = SimpleNamespace(buffer_grouping=[(), ()])
    manager.kv_cache_map = {123: _SlotCache({0: 3, 1: 7})}
    manager._request_id_to_state_index = {123: 99}
    manager.get_state_indices = MagicMock(
        side_effect=AssertionError("state-index lookup must not refresh the dummy mask")
    )
    # Put the viewed STATE group at index 1 so the lookup must forward the group id
    # and read the active cache rather than _request_id_to_state_index.
    empty_state_lg = SimpleNamespace(kind=CacheKind.STATE, pool_views=[])
    mamba_lg = SimpleNamespace(kind=CacheKind.STATE, pool_views=[object()])
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._kv_cache_manager = manager
    transceiver._reuse_adapter = SimpleNamespace(tokens_per_block=32)
    transceiver._page_table = SimpleNamespace(layer_groups=[empty_state_lg, mamba_lg])
    request = _make_v2_prompt_request(123, [])

    chunk = transceiver._create_chunk(request)

    assert chunk.block_ids_per_layer_groups[0].tolist() == []
    assert chunk.block_ids_per_layer_groups[1].tolist() == [7]
    manager.get_state_indices.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "manager_cls, expected",
    [
        (MambaHybridCacheManagerV2, True),
        pytest.param(MixedMambaHybridCacheManager, True, marks=pytest.mark.post_merge),
        pytest.param(CppMambaHybridCacheManager, True, marks=pytest.mark.post_merge),
        pytest.param(MambaCacheManager, True, marks=pytest.mark.post_merge),
        pytest.param(PythonMambaCacheManager, True, marks=pytest.mark.post_merge),
        pytest.param(KVCacheManager, False, marks=pytest.mark.post_merge),
        (KVCacheManagerV2, False),
    ],
)
def test_cache_keeps_recurrent_state_flag_mro(manager_cls: type, expected: bool) -> None:
    """Every V1/V2 recurrent cache manager class reports keeps_recurrent_state through MRO."""
    from tensorrt_llm._torch.pyexecutor.resource_manager import cache_keeps_recurrent_state

    assert cache_keeps_recurrent_state(manager_cls) is expected
    assert cache_keeps_recurrent_state(object.__new__(manager_cls)) is expected


@pytest.mark.parametrize(
    "max_beam_width, has_connector, expected",
    [
        (2, False, "max_beam_width > 1"),
        # A KV connector alone no longer forces a fallback: it is supported
        # through the pool-layout registration path, so the manager is returned
        # unchanged and nothing is raised.
        (1, True, None),
        # With beam search still incompatible, the connector must not appear in
        # the reason list -- it is not what makes this configuration unsupported.
        (2, True, "max_beam_width > 1"),
    ],
)
def test_v2_hybrid_incompatibility_fails_without_cpp_fallback(
    monkeypatch: pytest.MonkeyPatch,
    max_beam_width: int,
    has_connector: bool,
    expected: str | None,
) -> None:
    config = PretrainedConfig(
        architectures=["Qwen3_5MoeForCausalLM"],
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_value_heads=4,
        linear_num_key_heads=1,
        linear_value_head_dim=8,
    )
    model_config = ModelConfig(
        pretrained_config=config,
        sparse_attention_config=None,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
        lambda *args, **kwargs: MambaHybridCacheManagerV2,
    )
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True)
    llm_args = TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=kv_cache_config)

    def make_creator() -> KvCacheCreator:
        return KvCacheCreator(
            model_engine=SimpleNamespace(model=SimpleNamespace(model_config=model_config)),
            mapping=model_config.mapping,
            net_max_seq_len=64,
            kv_connector_manager=object() if has_connector else None,
            max_num_tokens=64,
            max_beam_width=max_beam_width,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            kv_cache_config=kv_cache_config,
            llm_args=llm_args,
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=False,
        )

    if expected is None:
        assert make_creator()._kv_cache_manager_cls is MambaHybridCacheManagerV2
        return

    with pytest.raises(NotImplementedError, match=expected):
        make_creator()


def _make_mgr(
    max_batch_size=4, max_draft_len=2, enable_attention_dp=False, use_replay_state_update=False
):
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=enable_attention_dp)
    pool = _get_mamba_hybrid_pool_size(max_batch_size, mapping)
    return PythonMambaCacheManager(
        d_state=8,
        d_conv=4,
        num_heads=4,
        n_groups=1,
        head_dim=8,
        num_layers=2,
        max_batch_size=pool,
        spec_state_size=max_batch_size,
        mapping=mapping,
        dtype=torch.float16,
        ssm_cache_dtype=torch.float16,
        speculative_num_draft_tokens=max_draft_len,
        use_replay_state_update=use_replay_state_update,
    )


@pytest.mark.post_merge
@skip_no_cuda
@pytest.mark.parametrize("enable_attention_dp", [False, True])
def test_python_mamba_resource_count_excludes_reserved_dummy_slots(enable_attention_dp):
    max_batch_size = 4
    mgr = _make_mgr(
        max_batch_size=max_batch_size,
        max_draft_len=2,
        enable_attention_dp=enable_attention_dp,
    )

    assert mgr.get_max_resource_count() == max_batch_size
    assert len(mgr.mamba_cache_free_blocks) == max_batch_size


@pytest.mark.post_merge
@skip_no_cuda
def test_replay_inactive_without_spec_config():
    mgr = _make_mgr(
        max_batch_size=2,
        max_draft_len=None,
        use_replay_state_update=True,
    )

    assert mgr.use_replay_state_update is False
    assert mgr.get_replay_state_update_metadata() is None


@contextlib.contextmanager
def _no_host_sync():
    """Fail on any host-device synchronization inside the block."""
    torch.cuda.synchronize()
    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)


@pytest.mark.post_merge
@skip_no_cuda
def test_python_mamba_slot_assignment_without_sync():
    """Requests and dummies joining the v1 manager reset their slots' replay state and
    seeds without synchronizing the stream (the previous decode step is still queued)."""
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1)
    mgr = PythonMambaCacheManager(
        d_state=8,
        d_conv=4,
        num_heads=4,
        n_groups=1,
        head_dim=8,
        num_layers=2,
        max_batch_size=_get_mamba_hybrid_pool_size(4, mapping),
        spec_state_size=4,
        mapping=mapping,
        dtype=torch.float16,
        ssm_cache_dtype=torch.float16,
        speculative_num_draft_tokens=2,
        use_replay_state_update=True,
        mamba_ssm_stochastic_rounding=True,
    )
    assert mgr.use_replay_state_update
    cache = mgr.mamba_cache
    assert isinstance(cache, PythonMambaCacheManager.SpeculativeState)
    cache.prev_num_accepted_tokens.fill_(5)
    cache.cache_buf_idx.fill_(1)
    seeds = mgr.get_mamba_ssm_rand_seed()
    seeds_before = seeds.clone()

    with _no_host_sync():
        mgr._prepare_mamba_cache_blocks([100, 101])
        # 100 is known: its slot is reset in place; 200 takes a new slot.
        mgr.add_dummy_requests([100, 200])

    slots = [mgr.mamba_cache_index[r] for r in (100, 101, 200)]
    for slot in slots:
        assert int(cache.prev_num_accepted_tokens[slot]) == 0
        assert int(cache.cache_buf_idx[slot]) == 0
    # Fresh assignments rotate their seeds; the dummy never reaches the seed rotation.
    for slot in slots[:2]:
        assert int(seeds[slot]) != int(seeds_before[slot])


@pytest.mark.post_merge
@skip_no_cuda
def test_python_mamba_kda_replay_seed_without_sync():
    """The v1 manager's disagg replay seed stages its slots and seeds the replay caches
    without synchronizing the stream."""
    num_layers, num_slots, dim, committed, num_spec = 2, 4, 6, 3, 2

    class _SpecState:
        conv: torch.Tensor
        kda_conv_q: torch.Tensor
        kda_conv_k: torch.Tensor
        kda_conv_v: torch.Tensor
        kda_k_cache: torch.Tensor
        kda_g_cache: torch.Tensor
        kda_v_cache: torch.Tensor
        kda_beta_cache: torch.Tensor
        prev_num_accepted_tokens: torch.Tensor

    cache = _SpecState()
    cache.conv = torch.randn(num_layers, num_slots, 3 * dim, committed, device="cuda")
    for name in ("kda_conv_q", "kda_conv_k", "kda_conv_v"):
        setattr(
            cache,
            name,
            torch.full((num_layers, num_slots, dim, committed + num_spec), 7.0, device="cuda"),
        )
    for name in ("kda_k_cache", "kda_g_cache", "kda_v_cache"):
        setattr(cache, name, torch.full((num_layers, num_slots, num_spec, dim), 7.0, device="cuda"))
    cache.kda_beta_cache = torch.full((num_layers, num_slots, num_spec, 3), 7.0, device="cuda")
    cache.prev_num_accepted_tokens = torch.full((num_slots,), 5, dtype=torch.int32, device="cuda")
    mgr = object.__new__(PythonMambaCacheManager)
    mgr._use_kda_replay_update = True
    mgr.SpeculativeState = _SpecState
    mgr.mamba_cache = cache
    mgr.mamba_cache_index = {101: 1, 202: 3}

    with _no_host_sync():
        mgr.seed_kda_replay_caches_for_disagg_gen([101, 202])

    assert cache.prev_num_accepted_tokens.tolist() == [5, 0, 5, 0]
    for slot in (1, 3):
        assert torch.equal(cache.kda_conv_q[:, slot, :, :committed], cache.conv[:, slot, :dim])
        assert not cache.kda_conv_q[:, slot, :, committed:].any()
        assert not cache.kda_k_cache[:, slot].any()
    assert (cache.kda_conv_q[:, 0] == 7.0).all()


@pytest.mark.post_merge
@skip_no_cuda
def test_padding_slot_not_held_by_parked_real():
    """Padding must not resolve to a slot owned by a parked real
    request outside the current batch."""
    mgr = _make_mgr(max_batch_size=4, max_draft_len=2)
    mgr._prepare_mamba_cache_blocks([100, 101, 102, 103])
    mgr.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID])
    # 102 and 103 are parked outside the current batch.
    request_ids = [100, 101, CUDA_GRAPH_DUMMY_REQUEST_ID]
    indices = mgr.get_state_indices(request_ids, [False, False, True])
    real_slots = {mgr.mamba_cache_index[r] for r in [100, 101, 102, 103]}
    assert indices[2] not in real_slots
    assert indices[2] == mgr.mamba_cache_index[CUDA_GRAPH_DUMMY_REQUEST_ID]


@pytest.mark.post_merge
@skip_no_cuda
def test_padding_survives_overlap_scheduler_pressure():
    """Under the overlap scheduler, prior-iter completions linger in
    mamba_cache_index, so N padding entries must not need N free
    slots."""
    mgr = _make_mgr(max_batch_size=4, max_draft_len=0)
    mgr._prepare_mamba_cache_blocks([100, 101, 102, 103])
    mgr.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID])
    # 1 real + 3 padding (attention-dp padded_batch_size=4 on this rank).
    request_ids = [100] + [CUDA_GRAPH_DUMMY_REQUEST_ID] * 3
    is_padding = [False] + [True] * 3
    indices = mgr.get_state_indices(request_ids, is_padding)
    dummy_slot = mgr.mamba_cache_index[CUDA_GRAPH_DUMMY_REQUEST_ID]
    assert indices[0] == mgr.mamba_cache_index[100]
    assert indices[1:] == [dummy_slot] * 3


@pytest.mark.post_merge
@skip_no_cuda
def test_all_draft_len_sentinels_share_one_slot():
    """All per-draft-len sentinels must collapse to a single slot, so
    the pool needs only +1 headroom regardless of max_draft_len."""
    max_batch_size, max_draft_len = 4, 3
    mgr = _make_mgr(max_batch_size=max_batch_size, max_draft_len=max_draft_len)
    mgr._prepare_mamba_cache_blocks([100, 101, 102, 103])

    sentinels = [CUDA_GRAPH_DUMMY_REQUEST_ID - k for k in range(max_draft_len + 1)]
    mgr.add_dummy_requests(sentinels)

    shared = mgr.mamba_cache_index[sentinels[0]]
    real_slots = {mgr.mamba_cache_index[r] for r in [100, 101, 102, 103]}
    assert shared not in real_slots
    for s in sentinels:
        assert mgr.mamba_cache_index[s] == shared
    assert mgr.mamba_cache_free_blocks == []


@pytest.mark.post_merge
@skip_no_cuda
def test_padding_slot_is_permanent():
    """free_resources drops a sentinel's index entry but the shared
    slot stays reserved for the next batch."""
    mgr = _make_mgr(max_batch_size=4, max_draft_len=2)
    sentinels = [CUDA_GRAPH_DUMMY_REQUEST_ID - k for k in range(3)]
    mgr.add_dummy_requests(sentinels)
    shared = mgr.mamba_cache_index[sentinels[0]]

    def _fake(rid):
        return SimpleNamespace(py_request_id=rid)

    for s in sentinels:
        mgr.free_resources(_fake(s))
        assert s not in mgr.mamba_cache_index
        assert shared not in mgr.mamba_cache_free_blocks

    assert mgr._padding_slot == shared


@pytest.mark.post_merge
@skip_no_cuda
def test_replay_update_mamba_states_uses_history_window():
    """Replay path accumulates PNAT until layer kernels write a checkpoint."""
    mgr = _make_mgr(max_batch_size=4, max_draft_len=5, use_replay_state_update=True)
    assert mgr.replay_step_width == 6
    assert mgr.replay_history_size == MIN_REPLAY_HISTORY_SIZE
    assert mgr.mamba_cache.prev_num_accepted_tokens.dtype == torch.int32
    assert mgr.mamba_cache.cache_buf_idx.dtype == torch.int32
    assert mgr.mamba_cache.old_x.shape[3] == MIN_REPLAY_HISTORY_SIZE
    assert mgr.mamba_cache.old_B.shape[3] == MIN_REPLAY_HISTORY_SIZE
    assert mgr.mamba_cache.old_dt.shape[4] == MIN_REPLAY_HISTORY_SIZE
    assert mgr.mamba_cache.old_dA_cumsum.shape[4] == MIN_REPLAY_HISTORY_SIZE

    mgr._prepare_mamba_cache_blocks([100, 101])
    slot_appended = mgr.mamba_cache_index[100]
    slot_checkpointed = mgr.mamba_cache_index[101]

    mgr.mamba_cache.prev_num_accepted_tokens[slot_appended] = 7
    mgr.mamba_cache.prev_num_accepted_tokens[slot_checkpointed] = 13
    mgr.mamba_cache.cache_buf_idx[slot_appended] = 0
    mgr.mamba_cache.cache_buf_idx[slot_checkpointed] = 1
    mgr.mamba_cache.conv.zero_()
    mgr.mamba_cache.intermediate_conv_window.zero_()
    mgr.mamba_cache.intermediate_conv_window[:, 0, 2] = 11.0
    mgr.mamba_cache.intermediate_conv_window[:, 1, 2] = 13.0

    state_indices = torch.tensor(
        [slot_appended, slot_checkpointed], dtype=torch.int32, device="cuda"
    )
    attn = SimpleNamespace(num_seqs=2, num_contexts=0)
    mgr.update_mamba_states(
        attn,
        torch.tensor([3, 3], dtype=torch.int32, device="cuda"),
        state_indices=state_indices,
    )

    assert mgr.mamba_cache.prev_num_accepted_tokens[slot_appended].item() == 10
    assert mgr.mamba_cache.prev_num_accepted_tokens[slot_checkpointed].item() == 3
    assert mgr.mamba_cache.cache_buf_idx[slot_appended].item() == 0
    assert mgr.mamba_cache.cache_buf_idx[slot_checkpointed].item() == 0
    assert torch.all(mgr.mamba_cache.conv[:, slot_appended] == 11.0)
    assert torch.all(mgr.mamba_cache.conv[:, slot_checkpointed] == 13.0)


@pytest.mark.post_merge
@skip_no_cuda
def test_replay_update_mamba_states_skips_dummy_slots():
    mgr = _make_mgr(max_batch_size=2, max_draft_len=5, use_replay_state_update=True)
    mgr._prepare_mamba_cache_blocks([100])
    mgr.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID])

    real_slot = mgr.mamba_cache_index[100]
    dummy_slot = mgr.mamba_cache_index[CUDA_GRAPH_DUMMY_REQUEST_ID]
    mgr.mamba_cache.prev_num_accepted_tokens[real_slot] = 13
    mgr.mamba_cache.prev_num_accepted_tokens[dummy_slot] = 13
    mgr.mamba_cache.cache_buf_idx[real_slot] = 1
    mgr.mamba_cache.cache_buf_idx[dummy_slot] = 1

    state_indices = torch.tensor(
        mgr.get_state_indices([100, CUDA_GRAPH_DUMMY_REQUEST_ID], [False, True]),
        dtype=torch.int32,
        device="cuda",
    )
    attn = SimpleNamespace(num_seqs=2, num_contexts=0)
    mgr.update_mamba_states(
        attn,
        torch.tensor([3, 3], dtype=torch.int32, device="cuda"),
        state_indices=state_indices,
    )

    assert mgr.mamba_cache.prev_num_accepted_tokens[real_slot].item() == 3
    assert mgr.mamba_cache.prev_num_accepted_tokens[dummy_slot].item() == 13
    assert mgr.mamba_cache.cache_buf_idx[real_slot].item() == 0
    assert mgr.mamba_cache.cache_buf_idx[dummy_slot].item() == 1


@skip_no_cuda
@pytest.mark.parametrize(
    (
        "position_source_values",
        "position_source_is_token_count",
        "expected_positions",
    ),
    [
        ([3, 2], True, [2, 1]),
        ([1, 3], False, [1, 3]),
    ],
)
def test_promote_mamba_state_fuses_replay_bookkeeping(
    position_source_values,
    position_source_is_token_count,
    expected_positions,
):
    intermediate = torch.arange(2 * 2 * 4 * 3, dtype=torch.float32, device="cuda").reshape(
        2, 2, 4, 3
    )
    dst = torch.zeros(2, 5, 3, dtype=torch.float32, device="cuda")
    src_state_indices = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    accepted_position_source = torch.tensor(
        position_source_values, dtype=torch.int32, device="cuda"
    )
    num_accepted_tokens = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
    dst_state_indices = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    replay_pnat = torch.tensor([0, 13, 0, 7, 0], dtype=torch.int32, device="cuda")
    replay_cache_buf_idx = torch.tensor([0, 1, 0, 1, 0], dtype=torch.int32, device="cuda")
    dummy_request_mask = torch.tensor([False, True], dtype=torch.bool, device="cuda")

    promote_conv_and_advance_replay_triton(
        dst,
        intermediate,
        src_state_indices,
        accepted_position_source,
        dst_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        position_source_is_token_count=position_source_is_token_count,
        replay_pnat=replay_pnat,
        replay_cache_buf_idx=replay_cache_buf_idx,
        dummy_request_mask=dummy_request_mask,
        step_width=4,
        replay_history_size=MIN_REPLAY_HISTORY_SIZE,
    )

    torch.testing.assert_close(dst[:, 1], intermediate[:, 0, expected_positions[0]])
    torch.testing.assert_close(dst[:, 3], intermediate[:, 1, expected_positions[1]])
    assert replay_pnat.tolist() == [0, 3, 0, 7, 0]
    assert replay_cache_buf_idx.tolist() == [0, 0, 0, 1, 0]
    # The plain promotion copies the same accepted states and has no bookkeeping to advance.
    plain_dst = torch.zeros_like(dst)
    _promote_mamba_state_triton(
        plain_dst,
        intermediate,
        src_state_indices,
        accepted_position_source,
        dst_state_indices,
        position_source_is_token_count=position_source_is_token_count,
    )
    assert torch.equal(plain_dst, dst)


@skip_no_cuda
def test_promote_mamba_state_advances_replay_rows_at_replay_slots():
    """With replay slots, the fused bookkeeping advances PNAT and the active buffer in those rows of strided 16-byte
    metadata rows, as it advances the destination state slots' rows of contiguous bookkeeping, and promotes the same
    convolution states."""
    intermediate = torch.arange(2 * 2 * 4 * 3, dtype=torch.float32, device="cuda").reshape(
        2, 2, 4, 3
    )
    src_state_indices = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    num_accepted_tokens = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
    dst_state_indices = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    replay_indices = torch.tensor([4, 0], dtype=torch.int32, device="cuda")
    dummy_request_mask = torch.zeros(2, dtype=torch.bool, device="cuda")

    def promote(replay_pnat, replay_cache_buf_idx, **kwargs):
        dst = torch.zeros(2, 5, 3, dtype=torch.float32, device="cuda")
        promote_conv_and_advance_replay_triton(
            dst,
            intermediate,
            src_state_indices,
            num_accepted_tokens,
            dst_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            position_source_is_token_count=True,
            replay_pnat=replay_pnat,
            replay_cache_buf_idx=replay_cache_buf_idx,
            dummy_request_mask=dummy_request_mask,
            step_width=4,
            replay_history_size=MIN_REPLAY_HISTORY_SIZE,
            **kwargs,
        )
        return dst

    coupled_pnat = torch.tensor([0, 13, 0, 7, 0], dtype=torch.int32, device="cuda")
    coupled_buf = torch.tensor([0, 1, 0, 1, 0], dtype=torch.int32, device="cuda")
    coupled_dst = promote(coupled_pnat, coupled_buf)

    # [PNAT, active buffer, ring start, padding] per replay slot; rows 4 and 0 hold the requests' bookkeeping.
    meta = torch.full((6, 4), -1, dtype=torch.int32, device="cuda")
    meta[4, :2] = torch.tensor([13, 1], dtype=torch.int32)
    meta[0, :2] = torch.tensor([7, 1], dtype=torch.int32)
    separate_dst = promote(meta[:, 0], meta[:, 1], replay_indices=replay_indices)

    assert torch.equal(separate_dst, coupled_dst)
    # 13 + 4 > 16 wrote a checkpoint: PNAT restarts at the accepted count and the buffer flips; 7 + 2 appends.
    assert coupled_pnat.tolist() == [0, 3, 0, 9, 0]
    assert coupled_buf.tolist() == [0, 0, 0, 1, 0]
    expected_meta = torch.full((6, 4), -1, dtype=torch.int32)
    expected_meta[4, :2] = torch.tensor([3, 0], dtype=torch.int32)
    expected_meta[0, :2] = torch.tensor([9, 1], dtype=torch.int32)
    assert torch.equal(meta.cpu(), expected_meta)


@pytest.mark.post_merge
@pytest.mark.parametrize("replay", [True, False], ids=["replay", "intermediate"])
def test_cpp_hybrid_replay_bookkeeping_is_fused_into_conv_promotion(monkeypatch, replay):
    """The replay path promotes the accepted conv states and advances its bookkeeping in one fused launch; the
    intermediate path promotes the SSM and conv states with the plain promotion and no bookkeeping."""
    mgr = object.__new__(CppMambaHybridCacheManager)
    mgr.local_num_mamba_layers = 1
    mgr._use_replay_state_update = replay
    mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.tensor([False, True]), site=CopySite.RECURRENT_DUMMY_MASK
    )
    mgr.prev_num_accepted_tokens = torch.tensor([13, 7], dtype=torch.int32)
    mgr.cache_buf_idx = torch.tensor([1, 0], dtype=torch.int32)
    mgr.replay_step_width = 4
    mgr.replay_history_size = MIN_REPLAY_HISTORY_SIZE
    mgr.intermediate_state_indices = torch.arange(2, dtype=torch.int32)
    mgr.all_conv_states = torch.empty(0)
    mgr.intermediate_conv_states = torch.empty(0)
    mgr.all_ssm_states = torch.empty(1)
    mgr.intermediate_ssm_states = torch.empty(1)
    mgr._commit_gdn_cached_replay_history_layers = MagicMock()

    fused_calls = []
    plain_calls = []
    legacy_module = "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy"
    monkeypatch.setattr(
        f"{legacy_module}.promote_conv_and_advance_replay_triton",
        lambda *args, **kwargs: fused_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        f"{legacy_module}._promote_mamba_state_triton",
        lambda *args, **kwargs: plain_calls.append((args, kwargs)),
    )

    if not hasattr(mgr, "_dummy_request_mask"):
        mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
            torch.zeros(64, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
        )
    mgr.update_mamba_states(
        (SimpleNamespace(num_seqs=2, num_contexts=0)),
        torch.tensor([3, 2], dtype=torch.int32),
        state_indices=torch.tensor([0, 1], dtype=torch.int32),
    )

    if not replay:
        mgr._commit_gdn_cached_replay_history_layers.assert_not_called()
        assert not fused_calls
        assert len(plain_calls) == 2
        assert plain_calls[0][0][0] is mgr.all_ssm_states
        assert plain_calls[1][0][0] is mgr.all_conv_states
        for _, kwargs in plain_calls:
            assert kwargs == {"position_source_is_token_count": True}
        return
    mgr._commit_gdn_cached_replay_history_layers.assert_called_once()
    assert not plain_calls
    assert len(fused_calls) == 1
    args, kwargs = fused_calls[0]
    assert args[0] is mgr.all_conv_states
    assert kwargs["num_accepted_tokens"].tolist() == [3, 2]
    assert kwargs["replay_pnat"] is mgr.prev_num_accepted_tokens
    assert kwargs["replay_cache_buf_idx"] is mgr.cache_buf_idx
    assert kwargs["dummy_request_mask"].tolist() == [False, True]
    assert kwargs["step_width"] == 4
    assert kwargs["replay_history_size"] == MIN_REPLAY_HISTORY_SIZE
    # The replay slots are the destination state slots.
    assert kwargs.get("replay_indices") is None


@skip_no_cuda
def test_v2_hybrid_fused_replay_promotion_matches_unfused_path():
    """The one-launch promotion leaves the conv states and replay bookkeeping of the
    per-step reference (_advance_replay_state, then per-layer promotion). The bookkeeping
    lives in PRIVATE rows addressed by replay slots other than the state slots."""
    from tensorrt_llm._torch.modules.fla import cache_manager as fla_cache_manager

    num_layers, batch_size = 3, 4
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=batch_size,
        num_mamba_layers=num_layers,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        speculative_state=GDNCachedReplayState(4),
        conv_state_layout="q_k_v",
    )
    try:
        assert isinstance(mgr, Qwen35HybridCacheManager)
        state = mgr._speculative_state
        assert isinstance(state, GDNCachedReplayState)
        assert state._stacked_conv is not None
        torch.manual_seed(0)
        state.intermediate_conv.normal_()
        for conv in mgr.all_conv_states:
            conv.normal_()
        slots = torch.tensor([1, 3, 0, 2], dtype=torch.int32, device="cuda")
        assert mgr.replay_layer_group_id is not None
        replay_slots = torch.tensor([5, 2, 7, 0], dtype=torch.int32, device="cuda")
        assert int(replay_slots.max()) < state.prev_num_accepted_tokens.shape[0]
        state.prev_num_accepted_tokens.copy_(
            torch.randint(0, state.replay_history_size, state.prev_num_accepted_tokens.shape)
        )
        state.cache_buf_idx.copy_(torch.randint(0, 2, state.cache_buf_idx.shape))
        mgr._dummy_request_mask[:batch_size] = torch.tensor([False, False, True, False])
        num_accepted = torch.tensor([1, 4, 2, 3], dtype=torch.int32, device="cuda")

        ref_conv = [conv.clone() for conv in mgr.all_conv_states]
        ref_meta = fla_cache_manager.ReplayStateUpdateMetadata(
            state.prev_num_accepted_tokens.clone(),
            state.cache_buf_idx.clone(),
            state.replay_step_width,
            state.replay_history_size,
        )
        fla_cache_manager._advance_replay_state(
            ref_meta, replay_slots, num_accepted, mgr._dummy_request_mask[:batch_size].clone()
        )
        for layer, dst in enumerate(ref_conv):
            for g in range(batch_size):
                dst[slots[g]] = state.intermediate_conv[layer, g, num_accepted[g] - 1]

        state.commit_all_layers = MagicMock()
        mgr.update_mamba_states(
            SimpleNamespace(
                num_seqs=batch_size,
                num_contexts=0,
                mamba_metadata=SimpleNamespace(
                    replay_state_indices=replay_slots, replay_active_width=4
                ),
            ),
            num_accepted,
            state_indices=slots,
        )
        torch.cuda.synchronize()
        for conv, ref in zip(mgr.all_conv_states, ref_conv):
            assert torch.equal(conv, ref)
        assert torch.equal(state.prev_num_accepted_tokens, ref_meta.prev_num_accepted_tokens)
        assert torch.equal(state.cache_buf_idx, ref_meta.cache_buf_idx)
    finally:
        mgr.shutdown()


@pytest.mark.post_merge
@skip_no_cuda
def test_attention_dp_dummy_has_reserved_slot_with_batch_size_one():
    mgr = _make_mgr(max_batch_size=1, max_draft_len=0, enable_attention_dp=True)
    mgr._prepare_mamba_cache_blocks([100])

    mgr.add_dummy_requests([ATTENTION_DP_DUMMY_REQUEST_ID])

    assert mgr.mamba_cache_free_blocks == []
    assert mgr.mamba_cache_index[100] != mgr._attention_dp_dummy_slot
    assert mgr.mamba_cache_index[ATTENTION_DP_DUMMY_REQUEST_ID] == mgr._attention_dp_dummy_slot

    mgr.free_resources(SimpleNamespace(py_request_id=ATTENTION_DP_DUMMY_REQUEST_ID))
    assert mgr._attention_dp_dummy_slot not in mgr.mamba_cache_free_blocks


@pytest.mark.post_merge
@skip_no_cuda
def test_update_mamba_states_mtp_path():
    """MTP forward path: update_mamba_states must scatter using the
    caller-supplied Mamba2Metadata-style state_indices tensor (partition
    order, padded to the captured batch size)."""
    mgr = _make_mgr()
    mgr._prepare_mamba_cache_blocks([100, 101, 102])

    ssm, conv = mgr.mamba_cache.temporal, mgr.mamba_cache.conv
    ssm.zero_()
    conv.zero_()
    mgr.mamba_cache.intermediate_ssm.fill_(7.0)
    mgr.mamba_cache.intermediate_conv_window.fill_(7.0)

    # Simulate mamba_metadata.state_indices — full captured batch of 4
    # (3 reals + 1 padding dummy on slot 0).
    state_indices = torch.tensor(
        [
            mgr.mamba_cache_index[100],
            mgr.mamba_cache_index[101],
            mgr.mamba_cache_index[102],
            0,
        ],
        dtype=torch.int32,
        device="cuda",
    )
    attn = SimpleNamespace(num_seqs=4, num_contexts=0)
    mgr.update_mamba_states(
        attn,
        torch.tensor([1, 1, 1, 1], dtype=torch.int32, device="cuda"),
        state_indices=state_indices,
    )

    for rid in [100, 101, 102]:
        slot = mgr.mamba_cache_index[rid]
        assert torch.all(ssm[:, slot] == 7.0)
        assert torch.all(conv[:, slot] == 7.0)


@pytest.mark.post_merge
@skip_no_cuda
def test_update_mamba_states_with_explicit_state_indices():
    mgr = _make_mgr()
    mgr._prepare_mamba_cache_blocks([200, 201, 202])

    ssm, conv = mgr.mamba_cache.temporal, mgr.mamba_cache.conv
    ssm.zero_()
    conv.zero_()
    mgr.mamba_cache.intermediate_ssm.fill_(3.0)
    mgr.mamba_cache.intermediate_conv_window.fill_(3.0)

    # Mimic csi.get_arg("slot_idx", truncate=True): int64, truncated
    # to current_length. One prefill (200), two generation (201, 202).
    state_indices = torch.tensor(
        [
            mgr.mamba_cache_index[200],
            mgr.mamba_cache_index[201],
            mgr.mamba_cache_index[202],
        ],
        dtype=torch.int64,
        device="cuda",
    )
    # num_contexts=1 means only indices [1:] are scattered (the gen slice).
    attn = SimpleNamespace(num_seqs=3, num_contexts=1)
    mgr.update_mamba_states(
        attn,
        torch.tensor([1, 1, 1], dtype=torch.int32, device="cuda"),
        state_indices=state_indices,
    )

    # Only 201 and 202 (the generation slice) should have been written.
    assert torch.all(ssm[:, mgr.mamba_cache_index[200]] == 0.0)
    for rid in [201, 202]:
        slot = mgr.mamba_cache_index[rid]
        assert torch.all(ssm[:, slot] == 3.0)
        assert torch.all(conv[:, slot] == 3.0)


@pytest.mark.post_merge
@skip_no_cuda
def test_non_mtp_pytorch_prepare_and_get_state_indices_flow():
    mgr = _make_mgr(max_batch_size=4, max_draft_len=0)
    # Simulate a non-MTP step: mix of context + generation requests,
    # plus a CUDA-graph padding dummy.
    context_ids = [400]
    gen_ids = [401, 402]
    mgr._prepare_mamba_cache_blocks(context_ids + gen_ids)
    mgr.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID])

    # All reals have distinct slots.
    reals = set(mgr.mamba_cache_index[r] for r in context_ids + gen_ids)
    assert len(reals) == 3
    # Dummy's slot is distinct from every real.
    assert mgr.mamba_cache_index[CUDA_GRAPH_DUMMY_REQUEST_ID] not in reals

    # What Mamba2Metadata.prepare would do: resolve indices for the
    # current padded batch (3 reals + 1 padding).
    request_ids = context_ids + gen_ids + [CUDA_GRAPH_DUMMY_REQUEST_ID]
    is_padding = [False, False, False, True]
    indices = mgr.get_state_indices(request_ids, is_padding)
    assert indices == [
        mgr.mamba_cache_index[400],
        mgr.mamba_cache_index[401],
        mgr.mamba_cache_index[402],
        mgr.mamba_cache_index[CUDA_GRAPH_DUMMY_REQUEST_ID],
    ]


def test_v2_hybrid_prepare_expect_snapshot_points():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = True
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=64,
            additional_snapshot_offsets_from_start=[128, 999],
            additional_snapshot_offsets_from_end=[0, 22, 999],
        ),
    )
    requests = [
        SimpleNamespace(prompt_len=150, expect_snapshot_points=[999]),
        SimpleNamespace(prompt_len=128, expect_snapshot_points=[]),
        SimpleNamespace(prompt_len=32, expect_snapshot_points=[]),
    ]

    mgr.prepare_expect_snapshot_points(requests)

    assert [request.expect_snapshot_points for request in requests] == [
        [64, 128, 150],
        [64, 106, 128],
        [10, 32],
    ]


def test_v2_hybrid_prepare_expect_snapshot_points_without_periodic_snapshots():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = True
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=0,
            additional_snapshot_offsets_from_start=[128],
            additional_snapshot_offsets_from_end=[0, 13],
        ),
    )
    request = SimpleNamespace(prompt_len=150, expect_snapshot_points=[])

    mgr.prepare_expect_snapshot_points([request])

    assert request.expect_snapshot_points == [128, 137, 150]


def _fp4_mla_snapshot_manager(**state_config) -> KimiK3HybridCacheManager:
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = True
    mgr.tokens_per_block = FP4_MLA_TOKENS_PER_BLOCK
    mgr._attention_cache_layout_policy = Fp4MlaV2CacheLayoutPolicy
    mgr.fp4_mla_layout = Fp4MlaCacheLayout(mgr)
    mgr._branch_snapshot_points = {}
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(**state_config),
    )
    return mgr


def test_v2_hybrid_fp4_mla_snapshot_points_align_to_cache_blocks():
    mgr = _fp4_mla_snapshot_manager(
        periodic_snapshot_interval=100,
        additional_snapshot_offsets_from_end=[0, 13],
    )
    requests = [
        SimpleNamespace(py_request_id=0, prompt_len=350, expect_snapshot_points=[]),
        SimpleNamespace(py_request_id=1, prompt_len=100, expect_snapshot_points=[]),
    ]

    mgr.prepare_expect_snapshot_points(requests)

    # 100 and 87 lie inside the first block and can never be reused; 200,
    # 300, 337, and 350 move down to the block that a reuse would end on.
    assert [request.expect_snapshot_points for request in requests] == [[128, 256], []]


def test_v2_hybrid_fp4_mla_branch_snapshot_point_aligns_prompt_end():
    mgr = _fp4_mla_snapshot_manager(periodic_snapshot_interval=0, enable_branch_snapshot=True)
    request = SimpleNamespace(
        py_request_id=3,
        prompt_len=300,
        context_current_position=0,
        expect_snapshot_points=[],
    )

    mgr.prepare_expect_snapshot_points([request])

    # The branch snapshot falls back to the prompt end, which FP4 MLA can
    # reuse only up to its last full block.
    assert request.expect_snapshot_points == [256]


def test_mamba_snapshot_rule_count_deduplicates_and_filters_unreachable_points():
    config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=0,
            additional_snapshot_offsets_from_start=[64, 65, 64],
            additional_snapshot_offsets_from_end=[0, 32, 4096],
        ),
    )

    assert _mamba_snapshot_rule_counts(config, 128, 32) == (4, 3)


def test_v2_hybrid_snapshot_sizing_scales_with_pp_and_explicit_rules():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.max_batch_size = 4
    mgr.mapping = Mapping(world_size=2, rank=0, tp_size=1, pp_size=2)
    mgr.max_seq_len = 128
    mgr.tokens_per_block = 32
    mgr._num_reserved_dummy_slots = 0
    config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=0,
            additional_snapshot_offsets_from_start=[64],
            additional_snapshot_offsets_from_end=[0, 32],
        ),
    )

    assert mgr._num_ssm_snapshots_for_capacity(512, config) == 24
    assert mgr._num_ssm_states_per_typical_request(128, config) == 4
    assert [desc.capacity for desc in mgr._typical_request_descs(128, config)] == [
        32,
        32,
        32,
        32,
    ]

    periodic_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=48),
    )
    assert mgr._num_ssm_states_per_typical_request(47, periodic_config) == 1
    assert mgr._num_ssm_states_per_typical_request(48, periodic_config) == 2


@pytest.mark.parametrize(
    "states, num_tiers, reuse, pool_ratio, expected",
    [
        (None, 2, True, None, None),
        (1, 1, True, None, None),
        (1, 2, False, None, None),
        (1, 2, True, None, [128]),
        (2, 3, True, None, [64, 64]),
        (3, 2, True, None, [43, 43, 42]),
        # An explicit pool_ratio keeps its slot-count ratios in the cold tiers too.
        (2, 2, True, [0.5, 0.5], None),
    ],
)
def test_v2_hybrid_cold_typical_step(states, num_tiers, reuse, pool_ratio, expected) -> None:
    """cold_tier_states_per_request sizes the cold tiers from that many states per typical request."""
    config = KvCacheConfig(
        max_gpu_total_bytes=32 << 20,
        host_cache_size=0,
        avg_seq_len=128,
        enable_block_reuse=reuse,
        pool_ratio=pool_ratio,
        mamba_state_config=MambaStateConfig(
            additional_snapshot_offsets_from_start=[32, 64],
            additional_snapshot_offsets_from_end=[2],
            cold_tier_states_per_request=states,
        ),
    )
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.max_seq_len = 256
    step = mgr._cold_typical_step(config, num_tiers)
    if expected is None:
        assert step is None
    else:
        assert [desc.capacity for desc in step.kv_caches] == expected
        assert [desc.history_length for desc in step.kv_caches] == [c - 1 for c in expected]


@pytest.mark.parametrize(
    "capacity, interval, from_start, from_end, reuse, branch, expected_states",
    [
        (128, 0, [], [], True, False, 1),
        (128, 256, [], [], True, False, 1),
        (47, 48, [], [], True, False, 1),
        # At the endpoint, the snapshot and live state have identical values but
        # separate storage so decoding can update the live state independently.
        (48, 48, [], [], True, False, 2),
        (49, 48, [], [], True, False, 2),
        (128, 48, [], [], True, False, 3),
        (128, 64, [], [], True, False, 3),
        # Capacity models a typical length, not a hard limit: offset 129 is
        # excluded from the from-start estimate. Each unique from-end offset
        # counts separately, even if it coincides with another modeled point
        # or needs a longer actual prompt to produce a positive position.
        (128, 0, [64, 64, 128, 129], [0, 64, 128], True, False, 6),
        (128, 64, [64, 64, 128, 129], [0, 32, 64, 128], True, False, 7),
        (128, 48, [64, 96], [0, 32, 64], True, False, 7),
        # Identical from-end offsets always coincide, regardless of prompt length.
        (128, 0, [], [0, 64, 64, 128, 129], True, False, 5),
        # max_seq_len is 256: reachable offsets above capacity still count,
        # but offsets at or above the maximum cannot yield a positive position.
        (128, 0, [], [128, 255, 255, 256, 4096], True, False, 3),
        (128, 0, [], [256], True, False, 1),
        (128, 0, [], [4096], True, False, 1),
        (128, 0, [], [256, 4096], True, True, 2),
        (128, 64, [32], [0], False, False, 1),
        # Even a zero length estimate reserves space for configured from-end rules.
        (0, 64, [32], [0], True, False, 2),
        (128, 0, [], [], True, True, 2),
        (128, 256, [], [], True, True, 2),
        (128, 64, [], [], True, True, 3),
        (128, 0, [32], [], True, True, 2),
        (128, 0, [], [0], True, True, 2),
    ],
)
def test_v2_hybrid_typical_state_count(
    capacity: int,
    interval: int,
    from_start: list[int],
    from_end: list[int],
    reuse: bool,
    branch: bool,
    expected_states: int,
) -> None:
    config = KvCacheConfig(
        max_gpu_total_bytes=32 << 20,
        host_cache_size=0,
        avg_seq_len=max(1, capacity),
        enable_block_reuse=reuse,
        block_reuse_config=BlockReuseConfig(enable_branch_snapshot=branch),
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=interval,
            additional_snapshot_offsets_from_start=from_start,
            additional_snapshot_offsets_from_end=from_end,
        ),
    )

    # The conservative estimate can exceed runtime placement for a particular
    # prompt length; expected_states includes one live state plus snapshots.
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.max_seq_len = 256
    assert mgr._num_ssm_states_per_typical_request(capacity, config) == expected_states


@pytest.mark.post_merge
def test_cpp_mamba_estimator_handles_disabled_snapshots_without_attention():
    manager = object.__new__(KVCacheManager)
    manager._primary_pool_memory_bytes = 4096
    manager._secondary_pool_memory_bytes = 0
    manager.linear_attention_metadata = SimpleNamespace(
        all_recurrent_states_bytes=64,
        states_snapshot_interval=0,
    )
    manager.max_attention_window_vec = [LinearCacheType.RECURRENT_STATES.value]
    manager.get_cache_bytes_per_token = lambda: 0
    manager.mapping = SimpleNamespace(pp_size=1)
    manager.max_batch_size = 4
    manager.max_seq_len = 128
    manager.tokens_per_block = 32
    manager.spec_config = None

    blocks = manager._calculate_max_num_blocks_for_linear_attention(
        KvCacheConfig(
            max_tokens=512,
            enable_block_reuse=False,
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=0),
        )
    )

    assert blocks[128] == (16, 0)
    assert blocks[LinearCacheType.RECURRENT_STATES.value] == (5, 0)


@pytest.mark.parametrize(
    "manager_cls",
    [
        MambaHybridCacheManagerV2,
        pytest.param(CppMambaHybridCacheManager, marks=pytest.mark.post_merge),
    ],
)
def test_hybrid_mtp_layout_honors_explicit_base_partition(
    manager_cls: type[MambaHybridCacheManagerV2 | CppMambaHybridCacheManager],
) -> None:
    model_config = _hybrid_cache_sizing_model_config(
        [
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ]
    )
    spec_config = MTPDecodingConfig(max_draft_len=1)
    expected_pp_layers = ([0, 1], [2, 3, 4])

    for rank in range(2):
        mapping = Mapping(
            world_size=2,
            rank=rank,
            tp_size=1,
            pp_size=2,
            pp_partition=[2, 2],
        )
        pp_layers, total_layers = get_pp_layers(
            5,
            mapping,
            spec_config=spec_config,
            layer_mask=[True] * 5,
        )
        assert total_layers == 5
        assert pp_layers == expected_pp_layers[rank]

        _, local_mamba_layers, local_attention_layers = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
        )
        assert local_mamba_layers == 1
        assert local_attention_layers == rank + 1

        cache_cost = manager_cls.get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=1,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            spec_config=spec_config,
        )
        assert cache_cost == (64 * (rank + 1), 2400)


def test_hybrid_separate_mtp_draft_estimator_has_no_mamba_state():
    model_config = _hybrid_cache_sizing_model_config(
        [
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ]
    )
    spec_config = MTPDecodingConfig(max_draft_len=1)

    for rank in range(2):
        mapping = Mapping(world_size=2, rank=rank, tp_size=1, pp_size=2)

        target_cost = MambaHybridCacheManagerV2.get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=1,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            spec_config=spec_config,
            use_separate_draft_kv_cache=True,
        )
        assert target_cost == (64, 2400)

        _, local_mamba_layers, local_attention_layers = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=spec_config,
            is_draft=True,
        )
        assert local_mamba_layers == 0
        assert local_attention_layers == rank

        draft_cost = MambaHybridCacheManagerV2.get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=1,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            num_layers=1,
            spec_config=spec_config,
            is_draft=True,
        )
        assert draft_cost == (64 * rank, 0)


@pytest.mark.parametrize(
    ("spec_config", "enable_attention_dp", "expected_intercept"),
    [
        (None, False, 320),
        (MTPDecodingConfig(max_draft_len=4), True, 384),
        (
            MTPDecodingConfig(
                max_draft_len=4,
                draft_len_schedule={1: 4, 2: 2, 3: 1},
            ),
            True,
            576,
        ),
    ],
)
def test_v2_hybrid_estimator_counts_dummy_states_without_attention_capacity(
    monkeypatch, spec_config, enable_attention_dp, expected_intercept
):
    monkeypatch.setattr(
        KVCacheManager,
        "get_cache_size_per_token",
        lambda *args, **kwargs: 11,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common._get_local_mamba_cache_layout",
        lambda *args, **kwargs: (
            SimpleNamespace(get_states_bytes_per_layer=lambda mapping: 64),
            1,
            1,
        ),
    )
    mapping = Mapping(
        world_size=1,
        tp_size=1,
        pp_size=1,
        enable_attention_dp=enable_attention_dp,
    )

    assert MambaHybridCacheManagerV2.get_cache_size_per_token(
        object(),
        mapping,
        max_batch_size=4,
        kv_cache_config=KvCacheConfig(),
        spec_config=spec_config,
    ) == (11, expected_intercept)


def test_v2_hybrid_attention_bound_is_snapshot_alignment_agnostic():
    model_config = _hybrid_cache_sizing_model_config(["linear_attention", "full_attention"])
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)

    def estimate(interval):
        return MambaHybridCacheManagerV2.get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=2,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=True,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=interval),
            ),
            tokens_per_block=32,
            max_seq_len=128,
        )

    aligned = estimate(32)
    unaligned = estimate(48)

    assert aligned[1] == unaligned[1]


def _base_attention_layer_configs(num_layers):
    return [
        AttentionLayerConfig(
            layer_id=LayerId(layer_idx),
            buffers=[BufferConfig(role="key", size=256)],
        )
        for layer_idx in range(num_layers)
    ]


def test_v2_hybrid_fp4_sizing_counts_hp_page_for_snapshot_lineage() -> None:
    model_config = _hybrid_cache_sizing_model_config(["linear_attention", "full_attention"])
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=32),
    )

    def estimate(attention_page_bytes_override: int) -> tuple[int, int]:
        return _estimate_mamba_hybrid_cache_cost(
            model_config,
            mapping,
            max_batch_size=2,
            kv_cache_config=kv_cache_config,
            tokens_per_block=32,
            max_seq_len=128,
            num_reserved_dummy_slots=0,
            include_explicit_snapshots=True,
            cap_partial_attention_snapshots=True,
            attention_slope_override=10,
            attention_page_bytes_override=attention_page_bytes_override,
        )

    without_hp_page = estimate(0)
    with_hp_page = estimate(7)

    # A retained partial attention page also pins the sequence's HP ring page.
    assert with_hp_page[0] == without_hp_page[0]
    assert with_hp_page[1] - without_hp_page[1] == 2 * 7


def _stub_buffer_grouping(layer_grouping, mamba_layers=(0, 2)):
    """``impl.buffer_grouping`` of a stub manager: one buffer per listed layer, SSM_STATE for the recurrent layers and
    KEY for the others."""
    return [
        [
            SimpleNamespace(
                layer_id=LayerId(layer),
                role=MambaRole.SSM_STATE if layer in mamba_layers else Role.KEY,
            )
            for layer in group
        ]
        for group in layer_grouping
    ]


class _LayerBackedMlaManager(KimiK3HybridCacheManager):
    def _region_providers(self):
        return tuple(
            provider
            for provider in super()._region_providers()
            if provider is not self.fp4_mla_layout
        )


def _fp4_mla_hybrid_manager_stub(
    manager_cls: type[KimiK3HybridCacheManager] = _LayerBackedMlaManager,
) -> KimiK3HybridCacheManager:
    """A hybrid V2 manager with KDA layers 0 and 2 and MLA layers 1 and 3."""
    mgr = object.__new__(manager_cls)
    mgr.pp_layers = [0, 1, 2, 3]
    mgr.layer_offsets = {layer: layer for layer in mgr.pp_layers}
    mgr._mamba_layer_mask = [True, False, True, False]
    mgr.mamba_pp_layers = [0, 2]
    # KimiK3HybridCacheManager reads this while building the cache config.
    mgr._kda_replay = mgr._speculative_state = None
    mgr.num_local_layers = 4
    mgr.local_num_mamba_layers = 2
    mgr.num_kv_heads_per_layer = [0, 1, 0, 1]
    mgr.head_dim_per_layer = [96] * 4
    mgr.ssm_bytes = 64
    mgr.conv_bytes = 32
    mgr._state_layout = SimpleNamespace(
        ssm_state_shape=(1, 4, 4),
        ssm_state_dtype=torch.float32,
        conv_state_shape=(8, 2),
        conv_state_dtype=torch.bfloat16,
    )
    mgr.max_batch_size = 1
    mgr.mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    mgr.max_seq_len = 128
    mgr.max_num_tokens = 128
    mgr.num_extra_kv_tokens = 0
    mgr._kv_reserve_draft_tokens = 0
    mgr.tokens_per_block = FP4_MLA_TOKENS_PER_BLOCK
    mgr.kv_factor = 1
    mgr._num_reserved_dummy_slots = 0
    mgr._minimum_live_gpu_quota = lambda: 0
    mgr.kv_cache_type = CacheTypeCpp.SELFKONLY
    mgr.dtype = DataType.NVFP4
    mgr.layer_specs = None
    mgr.max_attention_window_vec = [None] * 4
    return mgr


def _configure_fp4_mla_hybrid(mgr, pretrained_config) -> KVCacheManagerConfig:
    """Configure the FP4 MLA layout and build the cache config in the manager's order: declare the
    regions, build the layer configs, then lay the regions out beside them."""
    mgr.kv_cache_config = Fp4MlaV2CacheLayoutPolicy.configure_manager(
        mgr,
        KvCacheConfig(
            dtype="nvfp4",
            enable_partial_reuse=False,
            tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
        ),
        CacheTypeCpp.SELFKONLY,
        dtype=DataType.NVFP4,
        tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
        head_dim=96,
        pretrained_config=pretrained_config,
    )
    base_config = KVCacheManagerConfig(
        tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
        cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
        layers=_base_attention_layer_configs(4),
        initial_pool_ratio=[1.0],
    )
    # The manager's own order: the regions are declared before the layers are built (Kimi K3's KDA layers then
    # keep no buffers of their own) and laid out on the final layer list.
    mgr._declare_regions()
    config = MambaHybridCacheManagerV2._build_cache_config(mgr, base_config)
    # The placeholder bypasses typical-step sizing. Only the final layout knows the pool count.
    config = replace(config, initial_pool_ratio=None)
    return mgr._lay_out_regions(mgr._remove_zero_size_buffers(config))


def test_v2_hybrid_composes_fp4_mla_layout_with_ssm_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.delenv(KIMI_K3_FP8_KV_LAYERS_ENV, raising=False)
    mgr = _fp4_mla_hybrid_manager_stub()

    config = _configure_fp4_mla_hybrid(mgr, SimpleNamespace(kv_lora_rank=32))

    assert isinstance(config.layers[0], SsmLayerConfig)
    assert isinstance(config.layers[1], AttentionLayerConfig)
    assert isinstance(config.layers[2], SsmLayerConfig)
    assert isinstance(config.layers[3], AttentionLayerConfig)
    # One HP-ring virtual layer per FP4 MLA layer follows the model layers.
    assert len(config.layers) == 6
    assert all(layer.buffers[0].role == Role.MLA_HP_TAIL for layer in config.layers[4:])
    assert mgr.fp4_mla_layout._cache_manager_layer_ids == [LayerId(1), LayerId(3)]
    assert mgr.fp4_mla_layout._hp_manager_layer_ids == [LayerId(4), LayerId(5)]
    assert mgr.fp4_mla_layout._fp4_mla_compact_layer_idx(1) == 0
    assert mgr.fp4_mla_layout._fp4_mla_compact_layer_idx(3) == 1
    assert has_fp4_mla_cache_layout(mgr)
    assert mgr.get_buffers(0) is None
    assert mgr.get_buffers(2) is None

    mgr.impl = SimpleNamespace(
        buffer_grouping=[
            *_stub_buffer_grouping([[0, 2], [1, 3]]),
            [SimpleNamespace(layer_id=LayerId(layer), role=Role.MLA_HP_TAIL) for layer in (4, 5)],
        ]
    )
    assert mgr._get_pool_roles(0) == (MambaRole.SSM_STATE, None)
    assert mgr._get_pool_roles(2) == (Role.MLA_HP_TAIL, None)


def test_v2_hybrid_composes_fp8_fallback_with_fp4_mla_and_ssm_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.setenv(KIMI_K3_FP8_KV_LAYERS_ENV, "3")
    mgr = _fp4_mla_hybrid_manager_stub()
    pretrained_config = SimpleNamespace(
        model_type="kimi_linear",
        num_hidden_layers=4,
        kv_lora_rank=32,
        linear_attn_config={"full_attn_layers": [2, 4]},
    )

    config = _configure_fp4_mla_hybrid(mgr, pretrained_config)

    assert mgr.fp4_mla_layout._cache_manager_layer_ids == [LayerId(1)]
    assert mgr.fp4_mla_layout._fp8_mla_manager_layer_ids == [LayerId(3)]
    assert mgr.fp4_mla_layout._hp_manager_layer_ids == [LayerId(4)]
    assert [buffer.role for buffer in config.layers[3].buffers] == [Role.KEY]
    assert config.layers[3].buffers[0].size == (
        96 * torch.float8_e4m3fn.itemsize * FP4_MLA_TOKENS_PER_BLOCK
    )
    assert mgr.fp4_mla_layout.get_kv_cache_dtype(1) == DataType.NVFP4
    assert mgr.fp4_mla_layout.get_kv_cache_dtype(3) == DataType.FP8


def _fp8_fallback_pretrained_config() -> SimpleNamespace:
    """K3-like layer pattern: KDA layers 0 and 2, MLA layers 1 and 3."""
    return SimpleNamespace(
        model_type="kimi_linear",
        num_hidden_layers=4,
        kv_lora_rank=32,
        linear_attn_config={"full_attn_layers": [2, 4]},
    )


def _fp4_mla_hybrid_with_fp8_fallback(
    monkeypatch: pytest.MonkeyPatch,
    manager_cls: type[KimiK3HybridCacheManager] = KimiK3HybridCacheManager,
):
    """KDA layers 0 and 2, FP4 MLA layer 1, FP8-fallback MLA layer 3."""
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.setenv(KIMI_K3_FP8_KV_LAYERS_ENV, "3")
    mgr = _fp4_mla_hybrid_manager_stub(manager_cls)
    _configure_fp4_mla_hybrid(mgr, _fp8_fallback_pretrained_config())
    # Lifecycles: SSM layers, FP4 MLA latent cache, FP8 fallback, HP ring. The HP ring
    # sits on a virtual layer past the model layers, or on the FP4 layer itself when
    # the manager stores the MLA state in regions.
    hp_layer = mgr.fp4_mla_layout._hp_manager_layer_ids[0]
    mgr.impl = SimpleNamespace(
        buffer_grouping=[
            *_stub_buffer_grouping([[0, 2], [1], [3]]),
            [SimpleNamespace(layer_id=hp_layer, role=Role.MLA_HP_TAIL)],
        ]
    )
    return mgr


def test_k3_mla_latent_requires_full_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.setenv(KIMI_K3_FP8_KV_LAYERS_ENV, "3")
    mgr = _fp4_mla_hybrid_manager_stub(KimiK3HybridCacheManager)
    mgr.max_attention_window_vec[1] = 16
    with pytest.raises(ValueError, match="require full history"):
        _configure_fp4_mla_hybrid(mgr, _fp8_fallback_pretrained_config())


def test_v2_hybrid_fp4_disagg_role_mapping_covers_mla_and_ssm_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = _fp4_mla_hybrid_with_fp8_fallback(monkeypatch)

    kinds = mgr.get_disagg_role_mapper_kinds()

    # SSM state keeps the INDEXED Role.ALL fallback and convolution state its
    # SECTIONED reshard, while the MLA roles take the FP4 MLA layout per role.
    assert kinds[Role.ALL] == MapperKind.INDEXED
    assert MambaRole.SSM_STATE not in kinds
    assert kinds[MambaRole.CONV_STATE] == MapperKind.SECTIONED
    assert kinds[Role.KEY] == MapperKind.NHD
    assert kinds[Role.KEY_BLOCK_SCALE] == MapperKind.NHD
    assert kinds[Role.MLA_HP_TAIL] == MapperKind.REPLICATED
    # INDEXED stays the whole-manager fallback only, as the page-table
    # builder requires.
    assert [role for role, kind in kinds.items() if kind == MapperKind.INDEXED] == [Role.ALL]


def test_v2_hybrid_without_fp4_mla_keeps_its_disagg_role_mapping() -> None:
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.local_num_mamba_layers = 1

    kinds = mgr.get_disagg_role_mapper_kinds()

    assert kinds[Role.ALL] == MapperKind.INDEXED
    assert Role.KEY not in kinds
    assert Role.MLA_HP_TAIL not in kinds
    assert mgr.get_disagg_ignored_roles() == frozenset()


@pytest.mark.parametrize("kda_replay", [False, True])
def test_v2_hybrid_fp4_disagg_ignores_derived_mla_and_kda_replay_roles(
    monkeypatch: pytest.MonkeyPatch, kda_replay: bool
) -> None:
    mgr = _fp4_mla_hybrid_with_fp8_fallback(monkeypatch, KimiK3HybridCacheManager)
    mgr._kda_replay_region = (
        SimpleNamespace(roles=frozenset({DataRole("kda_conv_q")})) if kda_replay else None
    )

    ignored = mgr.get_disagg_ignored_roles()

    # The generation worker rebuilds V scales and packed V from K and K
    # scales, and seeds its KDA replay buffers from the transferred conv
    # state; neither is transferred.
    assert {Role.MLA_V_SCALE, Role.MLA_V_PACKED} <= ignored
    assert (DataRole("kda_conv_q") in ignored) == kda_replay
    assert ignored.isdisjoint(
        {
            Role.KEY,
            Role.KEY_BLOCK_SCALE,
            Role.MLA_HP_TAIL,
            MambaRole.SSM_STATE,
            MambaRole.CONV_STATE,
        }
    )


@pytest.mark.parametrize("manager_cls", [_LayerBackedMlaManager, KimiK3HybridCacheManager])
def test_v2_hybrid_fp4_disagg_global_layer_ids_cover_every_layer(
    monkeypatch: pytest.MonkeyPatch, manager_cls: type[MambaHybridCacheManagerV2]
) -> None:
    mgr = _fp4_mla_hybrid_with_fp8_fallback(monkeypatch, manager_cls)

    ids = [mgr.get_disagg_global_layer_ids(group) for group in range(4)]
    assert mgr._get_pool_roles(3) == (Role.MLA_HP_TAIL, None)

    # SSM layers and MLA latent caches (FP4 and FP8 fallback) map to 2 * L,
    # and the HP ring of FP4 layer 1 to 2 * 1 + 1, whether the ring sits on a
    # virtual layer or on layer 1 itself.
    assert ids == [[0, 4], [2], [6], [3]]
    all_ids = [gid for group in ids for gid in group]
    assert len(set(all_ids)) == len(all_ids)


def test_v2_hybrid_fp4_disagg_global_layer_ids_reject_unknown_virtual_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = _fp4_mla_hybrid_with_fp8_fallback(monkeypatch)
    mgr.impl = SimpleNamespace(buffer_grouping=_stub_buffer_grouping([[5]]))

    with pytest.raises(ValueError, match="Unknown hybrid attention layout layer 5"):
        mgr.get_disagg_global_layer_ids(0)


def _build_v2_hybrid_fp4_mla(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_disagg: bool = False,
    enable_block_reuse: bool = False,
    periodic_snapshot_interval: int = 0,
    additional_snapshot_offsets_from_end: tuple[int, ...] = (),
    layer_specs=None,
    pool_ratio=None,
    manager_cls=KimiK3HybridCacheManager,
) -> KimiK3HybridCacheManager:
    """A real Kimi K3 manager: KDA layer 0 and FP4 MLA layer 1, then any
    appended draft layers."""
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.delenv(KIMI_K3_FP8_KV_LAYERS_ENV, raising=False)
    return manager_cls(
        mamba_params=MambaKVCacheParams(
            state_size=8,
            conv_kernel=4,
            num_heads=4,
            n_groups=1,
            head_dim=8,
            mamba_layer_mask=[True, False],
            target_full_attention_layer_mask=[False, True],
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.float16,
            mamba_ssm_cache_dtype=torch.float16,
        ),
        kv_cache_config=KvCacheConfig(
            max_tokens=1024,
            dtype="nvfp4",
            enable_block_reuse=enable_block_reuse,
            enable_partial_reuse=False,
            pool_ratio=pool_ratio,
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=periodic_snapshot_interval,
                additional_snapshot_offsets_from_end=list(additional_snapshot_offsets_from_end),
            ),
        ),
        kv_cache_type=CacheTypeCpp.SELFKONLY,
        num_kv_heads=1,
        head_dim=96,
        tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
        max_seq_len=512,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        layer_mask=[False, True],
        vocab_size=1024,
        dtype=DataType.NVFP4,
        pretrained_config=SimpleNamespace(
            num_hidden_layers=2, kv_lora_rank=32, qk_rope_head_dim=64
        ),
        is_disagg=is_disagg,
        layer_specs=layer_specs,
    )


@skip_no_cuda
@pytest.mark.parametrize(
    "manager_cls",
    [_LayerBackedMlaManager, KimiK3HybridCacheManager],
    ids=["layer-configs", "k3-regions"],
)
def test_v2_hybrid_fp4_disagg_page_table_covers_every_role(
    monkeypatch: pytest.MonkeyPatch, manager_cls: type[MambaHybridCacheManagerV2]
) -> None:
    mgr = _build_v2_hybrid_fp4_mla(monkeypatch, is_disagg=True, manager_cls=manager_cls)
    try:
        assert has_fp4_mla_cache_layout(mgr)
        page_table = build_page_table_from_manager(mgr)

        state_groups = [lg for lg in page_table.layer_groups if isinstance(lg, MambaLayerGroup)]
        paged_groups = [lg for lg in page_table.layer_groups if isinstance(lg, AttentionLayerGroup)]
        assert len(state_groups) == 1
        # The FP4 latent cache and the HP ring are distinct lifecycles.
        assert len(paged_groups) == 2

        state_kinds = {
            frozenset(view.pool_role): view.mapper_kind for view in state_groups[0].pool_views
        }
        assert state_kinds[MAMBA_SSM_ROLE] == MapperKind.INDEXED
        assert state_kinds[MAMBA_CONV_ROLE] == MapperKind.SECTIONED
        assert [ll.global_layer_id for ll in state_groups[0].local_layers] == [0]

        paged_roles = {}
        for group in paged_groups:
            for view in group.pool_views:
                for role in view.pool_role:
                    paged_roles[role] = view.mapper_kind
        # V scales are derived on the generation worker and never transferred.
        assert paged_roles == {
            str(Role.KEY): MapperKind.NHD,
            str(Role.KEY_BLOCK_SCALE): MapperKind.NHD,
            str(Role.MLA_HP_TAIL): MapperKind.REPLICATED,
        }
        paged_ids = sorted(ll.global_layer_id for lg in paged_groups for ll in lg.local_layers)
        assert paged_ids == [2, 3]
        # The latent keeps every block; the HP ring keeps its ring's window.
        windows = {
            ll.global_layer_id: lg.sliding_window_size
            for lg in paged_groups
            for ll in lg.local_layers
        }
        assert windows == {2: None, 3: mgr.fp4_mla_layout.fp4_mla_hp_pool_size}
    finally:
        mgr.shutdown()


def _fp8_draft_layer_spec(global_layer_id: int) -> KVCacheStorageLayerSpec:
    return KVCacheStorageLayerSpec(
        global_layer_id=global_layer_id,
        owner=KVCacheLayerOwner.DRAFT,
        dtype=DataType.FP8,
        num_kv_heads=1,
        head_dim=96,
        buffer_roles=(Role.KEY,),
    )


@skip_no_cuda
def test_v2_hybrid_fp4_hosts_fp8_draft_layers_in_their_own_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = _build_v2_hybrid_fp4_mla(
        monkeypatch, is_disagg=True, layer_specs=(_fp8_draft_layer_spec(2),)
    )
    try:
        assert mgr.get_draft_kv_cache_view() is mgr
        assert mgr.draft_layer_ids == (2,)
        assert mgr.fp4_mla_layout.get_kv_cache_dtype(2) == DataType.FP8
        draft_pool = int(mgr.kv_cache_pool_mapping[2][0])
        draft_group = mgr.impl.get_buffer_group_id(LayerId(2), Role.KEY)
        assert mgr.layer_group_window_size(draft_group) is None
        assert draft_pool not in {int(mgr.kv_cache_pool_mapping[1][0])}
        assert mgr.fp4_mla_layout._draft_manager_layer_ids == (LayerId(2),)
        view = mgr.get_buffers(2, kv_layout="HND")
        assert view.dtype == torch.float8_e4m3fn
        assert tuple(view.shape[1:]) == (1, 1, FP4_MLA_TOKENS_PER_BLOCK, 96)

        page_table = build_page_table_from_manager(mgr)
        draft_groups = [
            lg
            for lg in page_table.layer_groups
            if isinstance(lg, AttentionLayerGroup)
            and [ll.global_layer_id for ll in lg.local_layers] == [4]
        ]
        # FP4 MLA transfer ids: draft layer 2 travels as 2 * 2.
        assert len(draft_groups) == 1
        assert [view.pool_role for view in draft_groups[0].pool_views] == [
            frozenset({str(Role.KEY)})
        ]

        # The warmup scrub reaches the draft pool as well as the target pools.
        view.view(torch.uint8).fill_(0x3C)
        mgr.check_invalid_values_in_kv_cache(fill_with_zero=True)
        assert int(view.view(torch.uint8).count_nonzero()) == 0
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize(
    ("has_draft", "pool_ratio"),
    [
        pytest.param(True, [0.3, 0.6, 0.1], id="infer-draft-share"),
        pytest.param(True, [0.2, 0.4, 0.3, 0.1], id="explicit-draft-share"),
        pytest.param(False, [0.3, 0.6, 0.1], id="target-only"),
    ],
)
def test_v2_hybrid_fp4_target_pool_ratio_gains_the_draft_share(
    monkeypatch: pytest.MonkeyPatch, has_draft: bool, pool_ratio: list[float]
) -> None:
    mgr = _build_v2_hybrid_fp4_mla(
        monkeypatch,
        layer_specs=(_fp8_draft_layer_spec(2),) if has_draft else (),
        pool_ratio=pool_ratio,
    )
    try:
        config = mgr.kv_cache_manager_py_config
        weights = config.initial_pool_ratio
        assert weights is not None
        mla = mgr.impl.get_buffer_group_id(LayerId(1), Role.KEY)
        ring = mgr.impl.get_buffer_group_id(
            mgr.fp4_mla_layout._hp_manager_layer_ids[0], Role.MLA_HP_TAIL
        )
        recurrent = mgr.impl.get_buffer_group_id(LayerId(0), MambaRole.SSM_STATE)
        target_scale = 1.0
        if has_draft:
            assert mgr.draft_layer_ids == (2,)
            draft = mgr.impl.get_buffer_group_id(LayerId(2), Role.KEY)
            if len(pool_ratio) == 3:
                # Token parity gives the draft and full-history MLA pools equal page counts.
                mla_bytes = mgr.region_layout.region(FP4_MLA_LATENT_REGION).bytes_per_slot()
                draft_bytes = sum(buf.size for buf in config.layers[2].buffers)
                assert weights[draft] / draft_bytes == pytest.approx(weights[mla] / mla_bytes)
                target_scale -= weights[draft]
            else:
                assert weights[draft] == pytest.approx(pool_ratio[2])
        assert [weights[recurrent], weights[mla], weights[ring]] == pytest.approx(
            [target_scale * share for share in (pool_ratio[0], pool_ratio[1], pool_ratio[-1])]
        )
    finally:
        mgr.shutdown()


def test_v2_hybrid_fp4_mla_snapshot_realignment_logs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.fp4_mla import cache_layout as fp4_mla_cache_layout

    messages = []
    monkeypatch.setattr(fp4_mla_cache_layout.logger, "info", messages.append)
    mgr = _fp4_mla_snapshot_manager()

    def align(request: LlmRequest) -> None:
        # as the hybrid manager calls its attention layout policy
        Fp4MlaV2CacheLayoutPolicy.align_snapshot_points(mgr, request)

    aligned = _make_v2_prompt_request(1, [1])
    aligned.expect_snapshot_points = [128, 256]
    align(aligned)
    assert aligned.expect_snapshot_points == [128, 256]
    assert messages == []

    moved = _make_v2_prompt_request(2, [1])
    moved.expect_snapshot_points = [100, 1000]
    align(moved)
    assert moved.expect_snapshot_points == [896]
    assert len(messages) == 1
    assert "[100, 1000] -> [896]" in messages[0]

    again = _make_v2_prompt_request(3, [1])
    again.expect_snapshot_points = [300]
    align(again)
    assert again.expect_snapshot_points == [256]
    assert len(messages) == 1


@skip_no_cuda
@pytest.mark.parametrize(
    "manager_cls",
    [_LayerBackedMlaManager, KimiK3HybridCacheManager],
    ids=["layer-configs", "k3-regions"],
)
@pytest.mark.parametrize(
    ("probe_len", "matched_len"),
    [
        (2 * FP4_MLA_TOKENS_PER_BLOCK + 1, 2 * FP4_MLA_TOKENS_PER_BLOCK),
        (2 * FP4_MLA_TOKENS_PER_BLOCK, FP4_MLA_TOKENS_PER_BLOCK),
    ],
    ids=["last-reusable-token-on-boundary", "last-reusable-token-mid-block"],
)
def test_v2_hybrid_fp4_mla_reuses_prefix_at_aligned_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    manager_cls: type[MambaHybridCacheManagerV2],
    probe_len: int,
    matched_len: int,
) -> None:
    """A probe of the first request's tokens reuses at most its prompt length minus one, and the
    match ends at a 128-token block boundary: all 256 tokens when it may reuse 256, the first block
    when it may reuse 255."""
    prompt_len = 2 * FP4_MLA_TOKENS_PER_BLOCK
    chunk_len = FP4_MLA_TOKENS_PER_BLOCK
    mgr = _build_v2_hybrid_fp4_mla(
        monkeypatch,
        enable_block_reuse=True,
        # 256 and 156; FP4 MLA moves 156 down to its cache block (128).
        additional_snapshot_offsets_from_end=(0, 100),
        manager_cls=manager_cls,
    )
    request = _make_v2_conversation_request(1, list(range(prompt_len)), "conv-1")
    probe = _make_v2_conversation_request(2, list(range(probe_len)), "conv-2")
    try:
        assert mgr.fp4_mla_context_only_cache is False
        assert (MLA_HP_RING_REGION in mgr.region_layout) == (
            manager_cls is KimiK3HybridCacheManager
        )
        mgr.prepare_expect_snapshot_points([request])
        assert request.expect_snapshot_points == [FP4_MLA_TOKENS_PER_BLOCK, prompt_len]
        assert mgr.prepare_context(request)
        batch = ScheduledRequests()
        batch.append_context_request(request)
        # One chunk per snapshot point, so the recurrent state is committed at both.
        for position in (chunk_len, prompt_len):
            assert mgr.resize_context(request, num_tokens=chunk_len)
            mgr.prepare_resources(batch)
            request.context_current_position = position
            mgr.update_context_resources(batch)
        state_index = mgr.get_state_indices([request.py_request_id], [False])[0]
        mgr.free_resources(request)

        mgr.prepare_expect_snapshot_points([probe])
        assert mgr.prepare_context(probe)
        probe_batch = ScheduledRequests()
        probe_batch.append_context_request(probe)
        mgr.prepare_resources(probe_batch)

        # The FP4 MLA pages, the HP ring page of the endpoint's last block and
        # the recurrent state committed at the endpoint are reused.
        assert probe.prepopulated_prompt_len == matched_len
        if matched_len == prompt_len:
            assert mgr.get_state_indices([probe.py_request_id], [False]) == [state_index]
        mgr.free_resources(probe)
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_fp4_mla_reuses_prefix_after_two_chunk_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first chunk resizes the FP4 MLA cache while the only snapshot is pending."""
    prompt_len = 2 * FP4_MLA_TOKENS_PER_BLOCK
    chunk_len = FP4_MLA_TOKENS_PER_BLOCK
    mgr = _build_v2_hybrid_fp4_mla(
        monkeypatch,
        enable_block_reuse=True,
        additional_snapshot_offsets_from_end=(0,),
    )
    request = _make_v2_conversation_request(1, list(range(prompt_len)), "conv-1")
    probe = _make_v2_conversation_request(2, list(range(prompt_len + 1)), "conv-2")
    try:
        assert mgr.fp4_mla_context_only_cache is False
        mgr.prepare_expect_snapshot_points([request])
        assert request.expect_snapshot_points == [prompt_len]
        assert mgr.prepare_context(request)

        batch = ScheduledRequests()
        batch.append_context_request(request)

        assert mgr.resize_context(request, num_tokens=chunk_len)
        mgr.prepare_resources(batch)
        request.context_current_position = chunk_len
        assert request.context_remaining_length == chunk_len
        mgr.update_context_resources(batch)

        assert mgr.resize_context(request, num_tokens=chunk_len)
        mgr.prepare_resources(batch)
        request.context_current_position = prompt_len
        assert request.context_remaining_length == 0
        mgr.update_context_resources(batch)

        state_index = mgr.get_state_indices([request.py_request_id], [False])[0]
        mgr.free_resources(request)

        mgr.prepare_expect_snapshot_points([probe])
        assert mgr.prepare_context(probe)
        probe_batch = ScheduledRequests()
        probe_batch.append_context_request(probe)
        mgr.prepare_resources(probe_batch)

        assert probe.prepopulated_prompt_len == prompt_len
        assert mgr.get_state_indices([probe.py_request_id], [False]) == [state_index]
        mgr.free_resources(probe)
    finally:
        mgr.shutdown()


def test_v2_hybrid_fp4_invalid_iterator_scans_physical_pools() -> None:
    physical = torch.empty((3, 4), dtype=torch.uint8)
    ssm = torch.empty((1, 2), dtype=torch.float32)
    conv = torch.empty((1, 2), dtype=torch.float32)
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr._attention_cache_layout_policy = Fp4MlaV2CacheLayoutPolicy
    layout = SimpleNamespace(
        _iter_fp4_mla_physical_pool_views=MagicMock(return_value=iter((physical,))),
        get_fp4_mla_hp_pool=MagicMock(),
    )
    mgr.fp4_mla_layout = layout
    mgr._recurrent_buffers = {
        (0, MambaRole.SSM_STATE): ssm,
        (0, MambaRole.CONV_STATE): conv,
    }

    views = list(MambaHybridCacheManagerV2._iter_cache_buffers_for_invalid_check((mgr)))

    expected = [physical, ssm, conv]
    assert [layer_id for layer_id, _ in views] == [-1, -1, -1]
    assert all(actual is wanted for (_, actual), wanted in zip(views, expected))
    layout._iter_fp4_mla_physical_pool_views.assert_called_once_with()
    layout.get_fp4_mla_hp_pool.assert_not_called()


def _install_default_v2_state(mgr):
    """Populate local layer IDs and declare the recurrent-layer regions for tests of V2 config building alone."""
    mgr._ledger_tokens_per_block = mgr.tokens_per_block
    mgr.mamba_pp_layers = [
        layer_id for layer_id in mgr.pp_layers if mgr._mamba_layer_mask[layer_id]
    ]
    mgr.layer_offsets = {layer_id: offset for offset, layer_id in enumerate(mgr.pp_layers)}
    mgr._declare_regions()


def _replay_layout_bytes(replay_layouts):
    """Bytes of one slot of the typed replay views, across layers."""
    return sum(
        dtype.itemsize * math.prod(shape)
        for layout in replay_layouts.values()
        for dtype, shape in layout.values()
    )


def test_v2_hybrid_typical_batch_splits_capacity_across_ssm_states_and_dummies():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.kv_cache_type = CacheTypeCpp.SELF
    mgr.head_dim_per_layer = [64, 64]
    mgr.pp_layers = [0, 1]
    mgr._mamba_layer_mask = [True, False]
    mgr.ssm_bytes = 64
    mgr.conv_bytes = 32
    mgr.max_attention_window_vec = [128, 128]
    mgr.max_batch_size = 2
    mgr.mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    mgr.max_seq_len = 128
    mgr.max_num_tokens = 128
    mgr.tokens_per_block = 32
    mgr.num_local_layers = 2
    mgr.local_num_mamba_layers = 1
    _install_default_v2_state(mgr)
    mgr._num_reserved_dummy_slots = 1
    mgr.dtype = DataType.HALF
    mgr.enable_swa_scratch_reuse = False
    mgr.enable_stats = False
    mgr.num_extra_kv_tokens = 0
    mgr.get_layer_bytes_per_token = lambda **kwargs: 8
    mgr._minimum_live_gpu_quota = lambda: 0
    kv_cache_config = KvCacheConfig(
        enable_partial_reuse=True,
        avg_seq_len=96,
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=48,
            additional_snapshot_offsets_from_start=[32],
            additional_snapshot_offsets_from_end=[0],
        ),
    )
    mgr.kv_cache_config = kv_cache_config
    constraints = [BatchDesc([KVCacheDesc(capacity=64, history_length=0)])]
    base_layers = _base_attention_layer_configs(2)
    base_config = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
        layers=base_layers,
        constraints=constraints,
    )

    config = mgr._build_cache_config(base_config)

    assert isinstance(config.layers[0], SsmLayerConfig)
    assert isinstance(config.layers[1], AttentionLayerConfig)
    assert int(config.layers[1].layer_id) == int(base_layers[1].layer_id)
    assert config.typical_step == BatchDesc(
        (
            [KVCacheDesc(capacity=20, history_length=19)]
            + [KVCacheDesc(capacity=19, history_length=18)] * 4
        )
        * 2
        + [KVCacheDesc(capacity=0, history_length=0)]
    )
    # The caller-provided constraint keeps its dummy-slot padding.
    assert (
        BatchDesc(
            [
                KVCacheDesc(capacity=64, history_length=0),
                KVCacheDesc(capacity=0, history_length=0),
            ]
        )
        in config.constraints
    )
    # An explicit SSM floor constraint is always emitted so the recurrent pool
    # can hold every live + reserved-dummy state slot even when the caller
    # supplies no constraints (e.g. avg_seq_len unset). It is built from
    # zero-capacity requests, so it costs no attention pages.
    required_ssm_slots = mgr._max_resident_sequences() + mgr._num_reserved_dummy_slots
    assert any(
        all(kv.capacity == 0 for kv in batch.kv_caches)
        and len(batch.kv_caches) >= required_ssm_slots
        for batch in config.constraints
    )
    assert sum(kv.capacity for kv in config.typical_step.kv_caches) == 2 * 96
    assert not hasattr(config.typical_step.kv_caches[0], "num_ssm_slots")


@skip_no_cuda
@pytest.mark.parametrize("pool_ratio", [None, [0.25, 0.75]])
@pytest.mark.parametrize(
    "interval, reuse, states_per_request, runtime_snapshots",
    [(0, True, 3, 2), (48, True, 5, 3), (192, True, 3, 2), (48, False, 1, 0)],
)
def test_v2_hybrid_typical_batch_accounts_for_snapshot_retention(
    pool_ratio: list[float] | None,
    interval: int,
    reuse: bool,
    states_per_request: int,
    runtime_snapshots: int,
) -> None:
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=2,
        max_num_tokens=128,
        kv_cache_config=KvCacheConfig(
            max_gpu_total_bytes=32 << 20,
            host_cache_size=0,
            enable_block_reuse=reuse,
            pool_ratio=pool_ratio,
            avg_seq_len=96,
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=interval,
                additional_snapshot_offsets_from_start=[32],
                additional_snapshot_offsets_from_end=[0],
            ),
        ),
    )
    try:
        config = mgr.kv_cache_manager_py_config
        assert isinstance(config.layers[0], SsmLayerConfig)
        assert isinstance(config.layers[1], AttentionLayerConfig)
        assert config.initial_pool_ratio == pool_ratio
        if pool_ratio is None:
            capacity_per_state, remainder = divmod(96, states_per_request)
            capacities = [
                capacity_per_state + int(i < remainder) for i in range(states_per_request)
            ]
            assert config.typical_step == BatchDesc(
                [
                    KVCacheDesc(capacity=capacity, history_length=capacity - 1)
                    for capacity in capacities
                ]
                * 2
                + [KVCacheDesc(capacity=0, history_length=0)]
            )
            assert sum(kv.capacity for kv in config.typical_step.kv_caches) == 2 * 96
            assert (
                BatchDesc(
                    [
                        KVCacheDesc(capacity=128, history_length=0),
                        KVCacheDesc(capacity=0, history_length=0),
                    ]
                )
                in config.constraints
            )
        else:
            assert config.typical_step is None

        # Snapshot retention affects the typical batch, not the feasibility floors.
        assert BatchDesc([KVCacheDesc(capacity=0, history_length=0)] * 3) in config.constraints
        assert len(config.constraints) == (2 if pool_ratio is None else 1)
        assert mgr.all_ssm_states[0].shape[0] >= 3

        request = LlmRequest(
            request_id=1,
            max_new_tokens=1,
            input_tokens=list(range(96)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        mgr.prepare_expect_snapshot_points([request])
        assert len(request.expect_snapshot_points) == runtime_snapshots
    finally:
        mgr.shutdown()


def test_v2_hybrid_warns_when_avg_seq_len_is_missing(monkeypatch):
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.max_seq_len = 4096
    warnings_seen = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2.logger.warning",
        lambda message: warnings_seen.append(message),
    )

    capacity = mgr._get_typical_request_capacity(KvCacheConfig())

    assert capacity == 2048
    assert len(warnings_seen) == 1
    assert "kv_cache_config.avg_seq_len" in warnings_seen[0]
    assert "max_seq_len / 2=2048" in warnings_seen[0]
    assert "workload's average total sequence length" in warnings_seen[0]


@skip_no_cuda
def test_v2_hybrid_fallback_warns_about_snapshot_retention(monkeypatch) -> None:
    warnings_seen = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2.logger.warning",
        lambda message: warnings_seen.append(message),
    )
    mgr = _build_v2_hybrid_with_mamba_layer(
        kv_cache_config=KvCacheConfig(max_gpu_total_bytes=32 << 20, host_cache_size=0),
    )
    try:
        assert len(warnings_seen) == 1
        assert "snapshot retention" in warnings_seen[0]
        assert "prompt-length upper bound" in warnings_seen[0]
    finally:
        mgr.shutdown()


def _live_quota_floor_stub(
    *,
    max_batch_size: int = 2,
    pp_size: int = 1,
    gen_preemption_headroom: int = 0,
    spec_config: MTPDecodingConfig | None = None,
    min_reserved_dummy_slots: int = 0,
) -> MambaHybridCacheManagerV2:
    """A V2 hybrid manager stub for live GPU-quota checks. No CUDA."""
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.layer_specs = None
    mgr._generation_kv_capacity_headroom = 1
    mgr._has_cp_helix = False
    mgr.max_batch_size = max_batch_size
    mgr.gen_preemption_headroom = gen_preemption_headroom
    mgr.mapping = Mapping(world_size=pp_size, rank=0, tp_size=1, pp_size=pp_size)
    mgr.local_num_mamba_layers = 1
    mgr._mamba_layer_mask = [True, False]
    mgr.ssm_bytes = 64
    mgr.conv_bytes = 32
    mgr.spec_config = spec_config
    mgr._min_reserved_dummy_slots = min_reserved_dummy_slots
    mgr._num_reserved_dummy_slots = max(
        _get_num_cuda_graph_padding_dummy_slots(spec_config, max_batch_size),
        min_reserved_dummy_slots,
    )
    mgr.tokens_per_block = 32
    mgr.num_local_layers = 2
    mgr.pp_layers = [0, 1]
    _install_default_v2_state(mgr)
    mgr.max_attention_window_vec = [128, 128]
    mgr.max_num_tokens = 128
    mgr.enable_swa_scratch_reuse = False
    mgr.get_layer_bytes_per_token = lambda **kwargs: 8
    mgr._attention_cache_bytes_per_token = lambda: 16
    mgr.kv_cache_config = KvCacheConfig(enable_partial_reuse=False)
    return mgr


@pytest.mark.cpu_only
def test_v2_hybrid_rejects_quota_below_live_state_floor():
    mgr = _live_quota_floor_stub(max_batch_size=2)
    minimum_quota = mgr._minimum_live_gpu_quota()

    base_config = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=minimum_quota - 1)],
        layers=[],
    )

    with pytest.raises(ValueError, match="too small for live recurrent states") as exc_info:
        mgr._build_cache_config(base_config)

    message = str(exc_info.value)
    assert f"got {minimum_quota - 1} bytes" in message
    assert f"need at least {minimum_quota} bytes" in message
    assert "max_batch_size=2" in message
    assert "pp_size=1" in message
    # The stub's floor still fits a smaller batch; the error should name it.
    feasible = mgr._largest_max_batch_size_for_gpu_quota(minimum_quota - 1)
    assert feasible == 1
    assert "Reduce max_batch_size" in message
    assert "a value of 1 would fit this quota" in message
    # The search must not leave the configured batch size mutated.
    assert mgr.max_batch_size == 2


@pytest.mark.cpu_only
def test_v2_hybrid_quota_error_names_a_feasible_max_batch_size():
    # The default trtllm-serve max_batch_size is 2048; a quota that only
    # covers 128 sequences should point at 128, not just the byte counts.
    requested = 2048
    feasible = 128
    mgr = _live_quota_floor_stub(max_batch_size=requested)
    tight = _live_quota_floor_stub(max_batch_size=feasible)
    quota = tight._minimum_live_gpu_quota()
    assert mgr._minimum_live_gpu_quota() > quota

    base_config = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=quota)],
        layers=[],
    )

    with pytest.raises(ValueError, match="too small for live recurrent states") as exc_info:
        mgr._build_cache_config(base_config)

    message = str(exc_info.value)
    assert f"max_batch_size={requested}" in message
    assert f"a value of {feasible} would fit this quota" in message
    assert "Even max_batch_size=1 does not fit" not in message
    assert mgr._largest_max_batch_size_for_gpu_quota(quota) == feasible
    assert mgr.max_batch_size == requested


@pytest.mark.cpu_only
def test_v2_hybrid_quota_error_when_even_batch_size_one_does_not_fit():
    mgr = _live_quota_floor_stub(max_batch_size=2, pp_size=2)
    one = _live_quota_floor_stub(max_batch_size=1, pp_size=2)
    quota = one._minimum_live_gpu_quota() - 1
    assert quota >= 0

    base_config = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=quota)],
        layers=[],
    )

    with pytest.raises(ValueError, match="too small for live recurrent states") as exc_info:
        mgr._build_cache_config(base_config)

    message = str(exc_info.value)
    assert "max_batch_size=2" in message
    assert "pp_size=2" in message
    assert "max_batch_size * pp_size = 4 sequences" in message
    assert "Even max_batch_size=1 does not fit this quota" in message
    assert "a value of" not in message
    assert mgr._largest_max_batch_size_for_gpu_quota(quota) == 0
    assert mgr.max_batch_size == 2


@pytest.mark.cpu_only
def test_v2_hybrid_quota_search_recomputes_dummy_slots_per_batch_size():
    # max_batch_size=2 reaches draft lengths {4, 2} (two dummy slots), while
    # max_batch_size=1 only reaches 4 (one dummy slot).
    spec_config = MTPDecodingConfig(max_draft_len=4, draft_len_schedule={1: 4, 2: 2})
    mgr = _live_quota_floor_stub(max_batch_size=2, spec_config=spec_config)
    one = _live_quota_floor_stub(max_batch_size=1, spec_config=spec_config)
    assert mgr._num_reserved_dummy_slots == 2
    assert one._num_reserved_dummy_slots == 1
    quota = one._minimum_live_gpu_quota()
    assert mgr._minimum_live_gpu_quota() > quota

    assert mgr._largest_max_batch_size_for_gpu_quota(quota) == 1
    # The search must not leave the configured state mutated.
    assert mgr.max_batch_size == 2
    assert mgr._num_reserved_dummy_slots == 2

    # Explicit reservation above the default padding count stays as a floor during search.
    reserved_mgr = _live_quota_floor_stub(max_batch_size=4, min_reserved_dummy_slots=3)
    reserved_one = _live_quota_floor_stub(max_batch_size=1, min_reserved_dummy_slots=3)
    assert reserved_mgr._num_reserved_dummy_slots == 3
    assert reserved_one._num_reserved_dummy_slots == 3
    reserved_quota = reserved_one._minimum_live_gpu_quota()
    assert reserved_mgr._largest_max_batch_size_for_gpu_quota(reserved_quota) == 1
    assert reserved_mgr.max_batch_size == 4
    assert reserved_mgr._num_reserved_dummy_slots == 3


@skip_no_cuda
@pytest.mark.parametrize(
    "spec_config",
    [
        None,
        MTPDecodingConfig(
            max_draft_len=4,
            acceptance_rate_window_size=8,
            acceptance_rate_threshold=0.5,
        ),
    ],
)
def test_v2_hybrid_snapshot_retention_preserves_live_state_floor(
    spec_config: MTPDecodingConfig | None,
) -> None:
    minimum_quotas = []
    for interval in (0, 32):
        mgr = _build_v2_hybrid_with_mamba_layer(
            max_batch_size=2,
            max_num_tokens=128,
            spec_config=spec_config,
            kv_cache_config=KvCacheConfig(
                max_gpu_total_bytes=32 << 20,
                host_cache_size=0,
                enable_partial_reuse=False,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=interval),
            ),
        )
        try:
            minimum_quotas.append(mgr._minimum_live_gpu_quota())
            dummy_slots = 1 if spec_config is None else 2
            assert mgr._num_reserved_dummy_slots == dummy_slots
            assert mgr.all_ssm_states[0].shape[0] >= 2 + dummy_slots
        finally:
            mgr.shutdown()

    assert minimum_quotas[0] == minimum_quotas[1]
    with pytest.raises(ValueError, match="too small for live recurrent states"):
        _build_v2_hybrid_with_mamba_layer(
            max_batch_size=2,
            max_num_tokens=128,
            spec_config=spec_config,
            kv_cache_config=KvCacheConfig(
                max_gpu_total_bytes=minimum_quotas[0] - 1,
                host_cache_size=0,
                enable_partial_reuse=False,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=32),
            ),
        )


def test_v2_hybrid_pure_mamba_rank_does_not_reserve_attention_page():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.layer_specs = None
    mgr._generation_kv_capacity_headroom = 1
    mgr._has_cp_helix = False
    mgr.max_batch_size = 2
    mgr.mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    mgr.local_num_mamba_layers = 1
    mgr._mamba_layer_mask = [True]
    mgr.ssm_bytes = 64
    mgr.conv_bytes = 32
    mgr._num_reserved_dummy_slots = 1
    mgr.tokens_per_block = 32
    mgr.num_local_layers = 1
    mgr.pp_layers = [0]
    _install_default_v2_state(mgr)
    mgr.max_attention_window_vec = [128]
    mgr.max_num_tokens = 128
    mgr.enable_swa_scratch_reuse = False
    mgr.get_layer_bytes_per_token = lambda **kwargs: 0
    mgr._attention_cache_bytes_per_token = lambda: 0
    mgr.kv_cache_config = KvCacheConfig(enable_block_reuse=False)

    assert mgr._minimum_live_gpu_quota() == 3 * (64 + 32)


@pytest.mark.post_merge
def test_cpp_hybrid_prepare_expect_snapshot_points():
    mgr = object.__new__(CppMambaHybridCacheManager)
    mgr.enable_block_reuse = True
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=64),
    )
    mgr.linear_attention_metadata = SimpleNamespace(states_snapshot_interval=64)
    requests = [
        SimpleNamespace(prompt_len=150, expect_snapshot_points=[999]),
        SimpleNamespace(prompt_len=128, expect_snapshot_points=[]),
        SimpleNamespace(prompt_len=32, expect_snapshot_points=[]),
    ]

    mgr.prepare_expect_snapshot_points(requests)

    assert [request.expect_snapshot_points for request in requests] == [
        [64, 128],
        [64, 128],
        [],
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("manager_cls", "owned_flags"),
    [
        (Fp4MlaKVCacheManagerV2, ("fp4_mla_context_only_cache",)),
        (MambaHybridCacheManagerV2, ()),
        (KimiK3HybridCacheManager, ("kda_context_only", "fp4_mla_context_only_cache")),
        (Glm5NextCacheManager, ("kda_context_only",)),
    ],
)
@pytest.mark.parametrize("kda", [False, True])
@pytest.mark.parametrize("fp4", [False, True])
def test_context_only_capability_preserves_owner_flags(
    manager_cls: type[KVCacheManagerV2],
    owned_flags: tuple[str, ...],
    kda: bool,
    fp4: bool,
) -> None:
    from tensorrt_llm._torch.pyexecutor.resource_manager import is_context_only_kv_cache

    mgr = object.__new__(manager_cls)
    layout = Fp4MlaCacheLayout(mgr)
    layout.fp4_mla_context_only_cache = fp4
    flags = {"kda_context_only": kda, "fp4_mla_context_only_cache": fp4}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mgr, "kda_context_only", kda, raising=False)
        patch.setattr(mgr, "fp4_mla_layout", layout, raising=False)
        assert is_context_only_kv_cache(mgr) is any(flags[flag] for flag in owned_flags)


@pytest.mark.post_merge
@pytest.mark.cpu_only
def test_mixed_hybrid_seeds_kda_replay_caches_after_state_transfer() -> None:
    """Neither the V1 KV base nor the resource-manager default shadows the recurrent step."""
    mgr = object.__new__(MixedMambaHybridCacheManager)
    mgr.seed_kda_replay_caches_for_disagg_gen = MagicMock()

    mgr.on_state_transfer_complete([7])

    mgr.seed_kda_replay_caches_for_disagg_gen.assert_called_once_with([7])


@skip_no_cuda
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda monkeypatch: _build_v2_mamba2_replay_manager(), id="mamba2"),
        pytest.param(lambda monkeypatch: _build_v2_gdn_replay_manager(), id="gdn"),
        pytest.param(
            lambda monkeypatch: _build_v2_gdn_replay_manager(Qwen4ExpHybridCacheManager),
            id="gdn-ple",
        ),
        pytest.param(
            lambda monkeypatch: _build_kda_replay_manager(
                model_manager_cls=KimiK3HybridCacheManager
            ),
            id="kda",
        ),
        pytest.param(
            lambda monkeypatch: _build_kda_replay_manager(model_manager_cls=Glm5NextCacheManager),
            id="kda-kpool",
        ),
        pytest.param(lambda monkeypatch: _build_v2_hybrid_fp4_mla(monkeypatch), id="kda-fp4-mla"),
    ],
)
def test_v2_hybrid_layout_has_state_layers(
    monkeypatch: pytest.MonkeyPatch,
    build: Callable[[pytest.MonkeyPatch], KVCacheManagerV2],
) -> None:
    """The KV connector is rejected by this layout fact for every recurrent family."""
    mgr = build(monkeypatch)
    try:
        assert has_state_layers(mgr)
    finally:
        mgr.shutdown()


@pytest.mark.post_merge
@pytest.mark.parametrize(
    ("allocated_offsets", "context_current_position", "expected_offset"),
    [
        ({9: 25}, 0, 25),
        ({7: 17, 9: 25}, 0, 17),
        ({7: 17, 9: 25}, 256, 25),
    ],
)
def test_cpp_hybrid_state_indices_skip_context_placeholders(
    allocated_offsets, context_current_position, expected_offset
):
    """Capacity-limited chunks use the next real snapshot/final block."""
    null_index = torch.iinfo(torch.int32).max
    block_offsets = torch.full((1, 1, 2, 10), null_index, dtype=torch.int32)
    for logical_index, pool_offset in allocated_offsets.items():
        block_offsets[0, 0, 0, logical_index] = pool_offset

    request = SimpleNamespace(
        py_request_id=0,
        prompt_len=314,
        is_context_finished=False,
        context_current_position=context_current_position,
        context_chunk_size=32,
        prepopulated_prompt_len=0,
        is_dummy=False,
    )
    mgr = object.__new__(CppMambaHybridCacheManager)
    mgr.local_num_mamba_layers = 1
    mgr.requests = [request]
    mgr.tokens_per_block = 32
    mgr.kv_cache_config = SimpleNamespace(enable_block_reuse=True)
    mgr.impl = SimpleNamespace(
        copy_batch_block_offsets=lambda *args: None,
        get_cache_block_ids=lambda *args: [],
    )
    mgr.host_block_offsets = block_offsets
    mgr.recurrent_states_pool_index = 0
    mgr.blocks_per_window = {LinearCacheType.RECURRENT_STATES.value: (1264, 0)}
    mgr._host_state_indices = torch.zeros(1, dtype=torch.int32)
    mgr._state_indices_buffer = DeviceCopyBuffer(
        torch.zeros(1, dtype=torch.int32), site=CopySite.RECURRENT_STATE_INDICES
    )
    mgr._row_indices = torch.arange(1, dtype=torch.long)
    mgr._request_id_to_state_index = {}
    mgr._request_id_to_is_dummy = {}
    mgr._dummy_request_mask_buffer = None

    mgr._setup_state_indices()

    assert mgr._host_state_indices.tolist() == [expected_offset]
    assert mgr.cuda_state_indices.tolist() == [expected_offset]
    assert mgr.get_state_indices([request.py_request_id], [False]) == [expected_offset]


def test_v2_block_reuse_commit_saves_ssm_snapshot_at_snapshot_point():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = True
    mgr.is_draft = False
    mgr.local_num_mamba_layers = 1
    mgr._branch_snapshot_points = {}
    mgr._branch_snapshots_taken_total = 0
    mgr._augment_tokens_for_block_reuse = lambda tokens, request, start, end: list(
        tokens[start:end]
    )
    mgr._mark_context_position_as_history = MagicMock()

    token_ids = list(range(150))
    request = _make_v2_prompt_request(0, token_ids)
    request.state = LlmRequestState.CONTEXT_INIT
    request.context_current_position = 137
    request.expect_snapshot_points = [137]
    kv_cache = SimpleNamespace(
        num_committed_tokens=0,
        commit=MagicMock(),
        stop_committing=MagicMock(),
    )

    mgr.try_commit_blocks(request, kv_cache)

    kv_cache.commit.assert_called_once_with(token_ids[:137])
    kv_cache.stop_committing.assert_not_called()
    mgr._mark_context_position_as_history.assert_called_once_with(request, kv_cache)

    # The remaining suffix advances request history but must not publish a
    # second attention/SSM snapshot beyond the configured boundary.
    kv_cache.num_committed_tokens = 137
    request.context_current_position = 150
    mgr.try_commit_blocks(request, kv_cache)

    kv_cache.commit.assert_called_once_with(token_ids[:137])
    kv_cache.stop_committing.assert_called_once_with()


# KvCacheTransceiverV2.commit_blocks_for_reuse keeps a received prompt that is not verified
# as written out of the reuse tree; the release-time commit must not publish it either.
@pytest.mark.cpu_only
@pytest.mark.parametrize("verified", [False, True])
def test_v2_hybrid_free_resources_commits_received_prompt_only_if_verified(mocker, verified):
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_cache_map = {7: SimpleNamespace(is_active=True)}
    mgr.try_commit_blocks = MagicMock()
    mgr._request_id_to_state_index = {}
    mgr._request_id_to_is_dummy = {}
    mgr._branch_snapshot_points = {}
    mgr._context_fork_hints = {}
    base_free_resources = mocker.patch.object(KVCacheManagerV2, "free_resources")
    request = SimpleNamespace(
        py_request_id=7, is_generation_only_request=True, py_kv_transfer_verified=verified
    )

    mgr.free_resources(request)

    assert mgr.try_commit_blocks.called is verified
    base_free_resources.assert_called_once_with(request, False)


def test_v2_hybrid_add_dummy_requests_forwards_encoder_output_lens(mocker):
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    base_add_dummy_requests = mocker.patch.object(
        KVCacheManagerV2, "add_dummy_requests", return_value=[]
    )

    mgr.add_dummy_requests([123], encoder_output_lens=[17])

    assert base_add_dummy_requests.call_args.kwargs["encoder_output_lens"] == [17]


@pytest.mark.parametrize(
    "manager_cls,base_cls",
    [
        (MambaHybridCacheManagerV2, KVCacheManagerV2),
        pytest.param(CppMambaHybridCacheManager, KVCacheManager, marks=pytest.mark.post_merge),
    ],
    ids=["v2", "cpp"],
)
def test_add_dummy_requests_forwards_capture_sampling_params(mocker, manager_cls, base_cls):
    """Regression test: model_engine.py's CUDA graph warmup path always
    passes capture_sampling_params (None on the greedy pass, a real
    SamplingParams on non-greedy passes) to whatever concrete
    kv_cache_manager is active. An override with an explicit signature
    that doesn't accept/forward this kwarg breaks warmup for that
    manager type with a TypeError.
    """
    mgr = object.__new__(manager_cls)
    base_add_dummy_requests = mocker.patch.object(base_cls, "add_dummy_requests", return_value=[])
    sampling_params = SamplingParams(temperature=0.9, top_p=0.95)

    mgr.add_dummy_requests([123], capture_sampling_params=sampling_params)

    assert base_add_dummy_requests.call_args.kwargs["capture_sampling_params"] is sampling_params


@pytest.mark.parametrize(
    "manager_cls",
    [
        MambaHybridCacheManagerV2,
        pytest.param(CppMambaHybridCacheManager, marks=pytest.mark.post_merge),
        pytest.param(MixedMambaHybridCacheManager, marks=pytest.mark.post_merge),
    ],
    ids=["v2", "cpp", "mixed"],
)
def test_hybrid_prepare_expect_snapshot_points_clears_when_reuse_disabled(manager_cls):
    mgr = object.__new__(manager_cls)
    mgr.enable_block_reuse = False
    mgr.kv_cache_config = KvCacheConfig(enable_block_reuse=False)
    request = SimpleNamespace(prompt_len=64, expect_snapshot_points=[64])

    mgr.prepare_expect_snapshot_points([request])

    assert request.expect_snapshot_points == []


@pytest.mark.post_merge
def test_cpp_hybrid_prepare_expect_snapshot_points_clears_for_disabled_interval():
    mgr = object.__new__(CppMambaHybridCacheManager)
    mgr.enable_block_reuse = True
    mgr.kv_cache_config = SimpleNamespace(
        enable_block_reuse=True,
        mamba_state_config=SimpleNamespace(periodic_snapshot_interval=0),
    )
    request = SimpleNamespace(prompt_len=150, expect_snapshot_points=[64])

    mgr.prepare_expect_snapshot_points([request])

    assert request.expect_snapshot_points == []


def test_expect_snapshot_points_binding_round_trip():
    request = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )

    assert request.expect_snapshot_points == []
    request.expect_snapshot_points = [64, 128]
    assert request.expect_snapshot_points == [64, 128]


@skip_no_cuda
def test_v2_hybrid_pool_ratio_controls_allocated_memory():
    def allocated_memory(pool_ratio):
        mgr = object.__new__(MambaHybridCacheManagerV2)
        mgr.kv_connector_manager = None
        mgr.is_estimating_kv_cache = False
        mgr.layer_specs = None
        mgr._generation_kv_capacity_headroom = 1
        mgr._has_cp_helix = False
        mgr.kv_cache_type = CacheTypeCpp.SELF
        mgr.head_dim_per_layer = [64, 64]
        mgr.pp_layers = [0, 1]
        mgr._mamba_layer_mask = [True, False]
        mgr.ssm_bytes = 64
        mgr.conv_bytes = 32
        mgr.max_attention_window_vec = [128, 128]
        mgr.max_batch_size = 2
        mgr.mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
        mgr.max_seq_len = 128
        mgr.max_num_tokens = 128
        mgr.tokens_per_block = 32
        mgr.num_local_layers = 2
        mgr.local_num_mamba_layers = 1
        _install_default_v2_state(mgr)
        mgr._num_reserved_dummy_slots = 1
        mgr.dtype = DataType.HALF
        mgr.enable_swa_scratch_reuse = False
        mgr.enable_stats = False
        mgr.num_extra_kv_tokens = 0
        mgr.get_layer_bytes_per_token = lambda **kwargs: 8

        kv_cache_config = KvCacheConfig(
            pool_ratio=pool_ratio,
            enable_partial_reuse=False,
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=64),
        )
        mgr.kv_cache_config = kv_cache_config
        base_config = KVCacheManagerConfig(
            tokens_per_block=32,
            cache_tiers=[GpuCacheTierConfig(quota=64 << 20)],
            layers=_base_attention_layer_configs(2),
            initial_pool_ratio=pool_ratio,
        )
        config = mgr._build_cache_config(base_config)
        runtime_manager = RuntimeKVCacheManager(config)
        try:
            statistics = runtime_manager.get_storage_statistics()

            def _slot_sizes(stat):
                # cpp binding exposes `slot_sizes`; the Python backend `slot_size`.
                return stat.slot_sizes if hasattr(stat, "slot_sizes") else stat.slot_size

            allocated_bytes = [
                int(stats.total) * sum(int(size) for size in _slot_sizes(stats))
                for stats in statistics
            ]
            return allocated_bytes, _introspection.current_gpu_ratio(runtime_manager)
        finally:
            runtime_manager.shutdown()

    low_mamba_allocation, low_actual_ratio = allocated_memory([0.25, 0.75])
    high_mamba_allocation, high_actual_ratio = allocated_memory([0.75, 0.25])

    assert low_actual_ratio == pytest.approx([0.25, 0.75])
    assert high_actual_ratio == pytest.approx([0.75, 0.25])
    assert high_mamba_allocation[0] > low_mamba_allocation[0]
    assert high_mamba_allocation[1] < low_mamba_allocation[1]


@skip_no_cuda
def test_v2_hybrid_snapshot_retention_changes_automatic_pool_allocation() -> None:
    def allocated_memory(
        pool_ratio: list[float] | None, interval: int = 64
    ) -> tuple[list[int], list[float]]:
        # State demand must exceed the GPU allocation granularity for the
        # automatic pool-ratio difference to be observable.
        mgr = _build_v2_hybrid_with_mamba_layer(
            max_batch_size=2,
            max_num_tokens=128,
            mamba_d_state=128,
            mamba_head_dim=128,
            mamba_num_heads=32,
            kv_cache_config=KvCacheConfig(
                max_gpu_total_bytes=64 << 20,
                host_cache_size=0,
                pool_ratio=pool_ratio,
                avg_seq_len=96,
                enable_partial_reuse=False,
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=interval),
            ),
        )
        try:
            assert mgr.kv_cache_manager_py_config.initial_pool_ratio == pool_ratio
            statistics = mgr.impl.get_storage_statistics()
            allocated_bytes = [
                int(stats.total) * sum(int(size) for size in stats.slot_sizes)
                for stats in statistics
            ]
            pool_groups = mgr.impl.get_life_cycle_pool_group_indices(0)
            ratios = _introspection.current_gpu_ratio(mgr.impl)
            return (
                [allocated_bytes[int(group)] for group in pool_groups],
                [ratios[int(group)] for group in pool_groups],
            )
        finally:
            mgr.shutdown()

    low_mamba_allocation, low_actual_ratio = allocated_memory([0.25, 0.75])
    high_mamba_allocation, high_actual_ratio = allocated_memory([0.75, 0.25])

    # Physical page sizes make the realized byte ratios approximate.
    assert low_actual_ratio == pytest.approx([0.25, 0.75], abs=0.01)
    assert high_actual_ratio == pytest.approx([0.75, 0.25], abs=0.01)
    assert high_mamba_allocation[0] > low_mamba_allocation[0]
    assert high_mamba_allocation[1] < low_mamba_allocation[1]

    assert allocated_memory([0.25, 0.75], interval=0) == (
        low_mamba_allocation,
        low_actual_ratio,
    )
    no_periodic_allocation, _ = allocated_memory(None, interval=0)
    periodic_allocation, _ = allocated_memory(None, interval=32)
    assert periodic_allocation[0] > no_periodic_allocation[0]
    assert periodic_allocation[1] < no_periodic_allocation[1]


# ---------------------------------------------------------------------------
# Cpp/V2 Mamba hybrid managers: recurrent-state allocation and reuse
#
# The Cpp pool is sized in
# KVCacheManager._calculate_max_num_blocks_for_linear_attention. It reserves a
# dedicated slot for each padding sentinel kind so dummy requests cannot evict
# live recurrent state. The V2 tests cover unified-pool state views, slot
# bookkeeping, replay, and snapshot reuse.
# ---------------------------------------------------------------------------


def _build_hybrid_with_mamba_layer(
    spec_config=None,
    max_batch_size=4,
    enable_block_reuse=False,
    periodic_snapshot_interval=256,
    is_estimating_kv_cache=False,
    dtype=DataType.HALF,
    mamba_layer_mask=None,
    attention_layer_mask=None,
    mamba_ssm_cache_dtype=torch.float16,
    use_replay_state_update=False,
):
    """Construct a real CppMambaHybridCacheManager with one mamba layer +
    one full-attention layer so the parent KVCacheManager goes through the
    linear-attention pool sizing path."""
    # Layer 0: mamba; Layer 1: full attention. Single rank, no MPI.
    mamba_mask = mamba_layer_mask or [True, False]
    attn_mask = attention_layer_mask or [False, True]
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    # Cap max_tokens to keep the real C++ pool allocation tiny.
    kv_cache_config = KvCacheConfig(
        max_tokens=512,
        enable_block_reuse=enable_block_reuse,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=periodic_snapshot_interval),
    )
    return CppMambaHybridCacheManager(
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_n_groups=1,
        mamba_head_dim=8,
        mamba_num_layers=sum(mamba_mask),
        mamba_layer_mask=mamba_mask,
        mamba_cache_dtype=torch.float16,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheTypeCpp.SELF,
        num_layers=sum(attn_mask),
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=max_batch_size,
        mapping=mapping,
        spec_config=spec_config,
        layer_mask=attn_mask,
        is_estimating_kv_cache=is_estimating_kv_cache,
        dtype=dtype,
        use_replay_state_update=use_replay_state_update,
    )


def _build_v2_hybrid_with_mamba_layer(
    max_batch_size=4,
    num_mamba_layers=1,
    num_attention_layers=1,
    num_draft_layers=0,
    num_kv_heads=4,
    mapping=None,
    spec_config=None,
    pretrained_config=None,
    use_replay_state_update=False,
    enable_block_reuse=False,
    enable_partial_reuse=True,
    block_reuse_policy="all_reusable",
    max_num_turns=1,
    periodic_snapshot_interval=0,
    additional_snapshot_offsets_from_end=None,
    enable_branch_snapshot=False,
    enable_attention_dp=False,
    enable_swa_scratch_reuse=False,
    dtype=DataType.HALF,
    kv_cache_dtype="auto",
    conv_state_layout="x_b_c",
    speculative_state=None,
    mamba_d_conv=4,
    mamba_num_heads=4,
    mamba_n_groups=1,
    mamba_ssm_cache_dtype=torch.float16,
    kda_replay_num_spec=None,
    enable_kv_pool_rebalance=False,
    max_tokens=512,
    max_gpu_total_bytes=0,
    kda_draft_records=False,
    cold_tier_offload_min_priority=None,
    host_cache_size=None,
    is_disagg=False,
    enable_stats=False,
    model_manager_cls=None,
    max_util_for_resume: float | None = None,
    kv_cache_config: KvCacheConfig | None = None,
    mamba_d_state: int = 8,
    mamba_head_dim: int = 8,
    max_num_tokens: int = 8192,
    is_draft: bool = False,
    joint_kv_cache_reuse: bool = False,
    cold_page_codec_provider=None,
) -> MambaHybridCacheManagerV2:
    """Construct a real MambaHybridCacheManagerV2."""
    # Draft layers of a combined speculative manager follow the model's layers in both masks.
    mamba_mask = [True] * num_mamba_layers + [False] * (num_attention_layers + num_draft_layers)
    attn_mask = [False] * num_mamba_layers + [True] * (num_attention_layers + num_draft_layers)
    if mapping is None:
        mapping = Mapping(
            world_size=1,
            rank=0,
            tp_size=1,
            pp_size=1,
            enable_attention_dp=enable_attention_dp,
        )
    if kv_cache_config is None:
        kv_cache_config = KvCacheConfig(
            max_tokens=max_tokens,
            max_gpu_total_bytes=max_gpu_total_bytes,
            enable_block_reuse=enable_block_reuse,
            enable_partial_reuse=enable_partial_reuse,
            block_reuse_config=BlockReuseConfig(
                policy=block_reuse_policy,
                max_num_turns=max_num_turns,
                enable_branch_snapshot=enable_branch_snapshot,
            ),
            **({} if max_util_for_resume is None else {"max_util_for_resume": max_util_for_resume}),
            enable_swa_scratch_reuse=enable_swa_scratch_reuse,
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=periodic_snapshot_interval,
                additional_snapshot_offsets_from_end=list(
                    additional_snapshot_offsets_from_end or []
                ),
            ),
            dtype=kv_cache_dtype,
            enable_kv_pool_rebalance=enable_kv_pool_rebalance,
            cold_tier_offload_min_priority=cold_tier_offload_min_priority,
            host_cache_size=host_cache_size,
        )
    if speculative_state is None and kda_replay_num_spec is not None:
        speculative_state = KDAReplayState(kda_replay_num_spec, draft_records=kda_draft_records)
    model_cls = (
        KimiK3HybridCacheManager
        if isinstance(speculative_state, KDAReplayState) or kda_draft_records
        else Qwen35HybridCacheManager
        if conv_state_layout == "q_k_v"
        else NemotronHybridCacheManager
    )
    if model_manager_cls is not None:
        model_cls = model_manager_cls

    class ModelStateManager(model_cls):
        def _initialize_spec_state(self):
            if getattr(self, "kda_context_only", False):
                return None
            if kda_draft_records and speculative_state is None:
                return KDAIntermediateState()
            if speculative_state is None:
                return super()._initialize_spec_state()
            elif isinstance(speculative_state, KDAReplayState):
                self._kda_replay = speculative_state
                self._kda_replay.validate(self._state_layout)
            else:
                from tensorrt_llm._torch.modules.fla.cache_manager import validate_gdn_layout

                validate_gdn_layout(self, speculative_state)
            return speculative_state

    manager_cls = ModelStateManager
    return manager_cls(
        mamba_params=MambaKVCacheParams(
            state_size=mamba_d_state,
            conv_kernel=mamba_d_conv,
            num_heads=mamba_num_heads,
            n_groups=mamba_n_groups,
            head_dim=mamba_head_dim,
            mamba_layer_mask=mamba_mask,
            target_full_attention_layer_mask=attn_mask,
            num_mamba_layers=num_mamba_layers,
            num_draft_layers=0,
            dtype=torch.float16,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        ),
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=num_kv_heads,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_num_tokens=max_num_tokens,
        max_batch_size=max_batch_size,
        mapping=mapping,
        spec_config=spec_config,
        layer_mask=attn_mask,
        **({"pretrained_config": pretrained_config} if pretrained_config is not None else {}),
        **(
            {"cold_page_codec_provider": cold_page_codec_provider}
            if cold_page_codec_provider is not None
            else {}
        ),
        vocab_size=1024,
        use_replay_state_update=use_replay_state_update,
        dtype=dtype,
        conv_state_layout=conv_state_layout,
        is_disagg=is_disagg,
        enable_stats=enable_stats,
        is_draft=is_draft,
        joint_kv_cache_reuse=joint_kv_cache_reuse,
        **(
            {"kda_draft_records": kda_draft_records}
            if issubclass(model_cls, KimiK3HybridCacheManager)
            else {"index_state_dim": 16}
            if issubclass(model_cls, Glm5NextCacheManager)
            else {}
        ),
    )


def _make_wide_spec_config(max_draft_len=2, tokens_per_gen_step=5):
    """Spec config whose per-step token width is wider than draft depth.

    This mirrors parallel-draft style metadata closely enough for cache-manager
    sizing without constructing the full speculative worker stack.
    """
    return SimpleNamespace(
        max_draft_len=max_draft_len,
        max_total_draft_tokens=tokens_per_gen_step - 1,
        tokens_per_gen_step=tokens_per_gen_step,
        spec_dec_mode=SimpleNamespace(use_one_engine=lambda: False),
    )


def _make_v2_conversation_request(
    request_id: int,
    tokens: list[int],
    conversation_id: str,
    retention: KvCacheRetentionConfig | None = None,
) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(),
        is_streaming=False,
        kv_cache_retention_config=retention,
    )
    request.py_conversation_params = ConversationParams(conversation_id=conversation_id)
    return request


def _run_v2_hybrid_context(
    manager: MambaHybridCacheManagerV2,
    request: LlmRequest,
    *,
    state_value: int | None = None,
    fill=None,
) -> None:
    """Run ``request``'s context; its prefill leaves ``state_value`` in every state row, or calls ``fill`` with the
    request's state slot, before the context commits."""
    manager.prepare_expect_snapshot_points([request])
    assert manager.prepare_context(request)
    num_tokens = request.context_remaining_length
    assert manager.resize_context(request, num_tokens=num_tokens)

    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_resources(batch)
    state_index = manager.get_state_indices([request.py_request_id], [False])[0]
    if fill is not None:
        fill(state_index)
    if state_value is not None:
        for buffer in (*manager.all_ssm_states, *manager.all_conv_states):
            buffer[state_index].fill_(state_value)
    request.context_current_position = request.prompt_len
    assert request.context_remaining_length == 0
    manager.update_context_resources(batch)


def _build_v2_inforward_snapshot_manager():
    return _build_v2_hybrid_with_mamba_layer(
        max_batch_size=2,
        num_mamba_layers=2,
        enable_block_reuse=True,
        block_reuse_policy="per_request",
        additional_snapshot_offsets_from_end=[2],
        conv_state_layout="q_k_v",
    )


def _make_v2_prompt_request(request_id: int, tokens: list[int]) -> LlmRequest:
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )


@skip_no_cuda
def test_region_policies_commit_only_the_selected_request_slots() -> None:
    """A reader must stop at token 64 when only one of two required regions retained token 96."""
    role = DataRole("cursor")

    class SplitManager(KimiK3HybridCacheManager):
        def __init__(self, **kwargs) -> None:
            super().__init__(
                checkpoint_policies={
                    RECURRENT_STATE_REGION: PeriodicCheckpoint(32),
                    "cursor": PeriodicCheckpoint(64),
                },
                **kwargs,
            )

        @staticmethod
        def _checkpoint_regions(geometry, offsets) -> tuple[Region, ...]:
            return (
                *KimiK3HybridCacheManager._checkpoint_regions(geometry, offsets),
                Region(
                    "cursor",
                    RegionLifeCycle(AllocationUnit.REQUEST, HandOff.DECLARED_POINTS),
                    (RegionLayer(0, (TensorPlane(role, (1,), torch.int32),)),),
                ),
            )

    manager = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=1,
        max_tokens=128,
        enable_block_reuse=True,
        enable_partial_reuse=False,
        model_manager_cls=SplitManager,
        conv_state_layout="q_k_v",
    )
    try:
        state_bytes = manager.region_layout.region(RECURRENT_STATE_REGION).bytes_per_slot()
        for length, copies in ((0, 0), (32, state_bytes), (64, 2 * state_bytes + 16)):
            # A retained partial attention page needs its own allowance once checkpoints start.
            attention = KVCacheManagerV2._get_quota_from_max_tokens(manager, length)
            if length:
                attention += manager._attention_cache_bytes_per_token() * manager.tokens_per_block
            live = (1 + manager._num_reserved_dummy_slots) * (state_bytes + 16)
            assert manager._get_quota_from_max_tokens(length) == attention + live + copies
        source = _make_v2_prompt_request(1, list(range(96)))
        manager.prepare_expect_snapshot_points([source])
        assert source.expect_snapshot_points == [32, 64, 96]
        assert manager.prepare_context(source)
        cursor = manager.get_region_buffer("cursor", 0, role)
        (recurrent_group,) = manager.get_region_group_ids(RECURRENT_STATE_REGION)
        (cursor_group,) = manager.get_region_group_ids("cursor")
        assert cursor.shape[1:] == (1,)
        assert cursor.stride(0) * cursor.element_size() == 16
        batch = ScheduledRequests()
        batch.append_context_request(source)
        for point in source.expect_snapshot_points:
            assert manager.resize_context(source, num_tokens=32)
            manager.prepare_resources(batch)
            state_slot = manager.get_request_state_slot(1, recurrent_group)
            cursor_slot = manager.get_request_state_slot(1, cursor_group)
            assert state_slot is not None and cursor_slot is not None
            manager.all_ssm_states[0][state_slot].fill_(point)
            cursor[cursor_slot].fill_(point)
            source.context_current_position = point
            manager.update_context_resources(batch)
        manager.free_resources(source)
        assert manager.get_request_state_slot(1, cursor_group) is None
        reader = _make_v2_prompt_request(2, list(range(97)))
        manager.prepare_expect_snapshot_points([reader])
        assert manager.prepare_context(reader)
        assert reader.prepopulated_prompt_len == 64
        assert manager.resize_context(reader, num_tokens=reader.context_remaining_length)
        batch = ScheduledRequests()
        batch.append_context_request(reader)
        manager.prepare_resources(batch)
        state_slot = manager.get_request_state_slot(2, recurrent_group)
        cursor_slot = manager.get_request_state_slot(2, cursor_group)
        assert state_slot is not None and cursor_slot is not None
        assert torch.all(manager.all_ssm_states[0][state_slot] == 64)
        assert cursor[cursor_slot].item() == 64
        manager.free_resources(reader)
    finally:
        manager.shutdown()


@skip_no_cuda
def test_v2_paired_draft_pool_publishes_its_blocks():
    """A paired draft pool commits its context blocks, so a later request reuses them.

    The draft pool holds no recurrent state, so it commits on the base class's
    block cadence rather than at the target's snapshot points.
    """
    mgr = _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=0,
        enable_block_reuse=True,
        is_draft=True,
        joint_kv_cache_reuse=True,
    )
    prompt_len = 2 * mgr.tokens_per_block
    request = _make_v2_prompt_request(1, list(range(prompt_len)))
    probe = _make_v2_prompt_request(2, list(range(prompt_len + 1)))
    try:
        _run_v2_hybrid_context(mgr, request)
        mgr.free_resources(request)

        mgr.prepare_expect_snapshot_points([probe])
        assert mgr.prepare_context(probe)
        assert probe.prepopulated_prompt_len == prompt_len
        mgr.free_resources(probe)
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_inforward_snapshot_commits_point_and_restores_prompt_end_state():
    # The snapshot at P = prompt_len - 2 holds the state the GDN layers left in the live slot;
    # the live slot gets the staged prompt-end state.
    mgr = _build_v2_inforward_snapshot_manager()
    try:
        assert mgr.inforward_snapshot_rows == 2  # max_batch_size
        request = _make_v2_prompt_request(1, list(range(1, 67)))
        mgr.prepare_expect_snapshot_points([request])
        assert request.expect_snapshot_points == [64]
        assert mgr.prepare_context(request)
        assert mgr.resize_context(request, num_tokens=66)
        request.context_chunk_size = 66
        request.py_mamba_inforward_snapshot_point = 64
        batch = ScheduledRequests()
        batch.append_context_request(request)
        mgr.prepare_resources(batch)
        assert mgr.inforward_snapshot_plan == {1: InforwardSnapshotEntry(0, 64, 64, 2)}
        assert request.py_mamba_inforward_snapshot_point is None

        # The forward: live slot = state at P, staging row 0 = state at the prompt end.
        slot = mgr.state_index(1)
        for layer in range(2):
            mgr.get_ssm_states(layer)[slot].fill_(1.0)
            mgr.get_conv_states(layer)[slot].fill_(1.0)
            stage_ssm, stage_conv = mgr.inforward_snapshot_stage_views(layer)
            stage_ssm[0].fill_(2.0)
            stage_conv[0].fill_(2.0)
        mgr.finish_inforward_snapshots(batch)
        assert mgr.inforward_snapshot_plan == {}
        torch.cuda.synchronize()
        request.context_current_position = 66
        mgr.update_context_resources(batch)
        assert mgr.kv_cache_map[1].num_committed_tokens == 64
        for layer in range(2):
            assert torch.all(mgr.get_ssm_states(layer)[slot] == 2.0)
            assert torch.all(mgr.get_conv_states(layer)[slot] == 2.0)

        # A sibling that shares the first 64 tokens resumes from the snapshot at P.
        sibling = _make_v2_prompt_request(2, list(range(1, 65)) + [500, 501, 502, 503])
        mgr.prepare_expect_snapshot_points([sibling])
        assert mgr.prepare_context(sibling)
        assert sibling.context_current_position == 64
        batch = ScheduledRequests()
        batch.append_context_request(sibling)
        mgr.prepare_resources(batch)
        torch.cuda.synchronize()
        sibling_slot = mgr.state_index(2)
        assert sibling_slot != slot
        for layer in range(2):
            assert torch.all(mgr.get_ssm_states(layer)[sibling_slot] == 1.0)
            assert torch.all(mgr.get_conv_states(layer)[sibling_slot] == 1.0)
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("reverse", [False, True], ids=["staging order", "reversed batch"])
def test_v2_inforward_snapshot_restores_every_planned_request_in_one_pass(reverse):
    # Each planned request's live slot gets its own staging row back, whether the rows come in
    # staging order (slice) or not (gather).
    mgr = _build_v2_inforward_snapshot_manager()
    try:
        requests = [
            _make_v2_prompt_request(rid, [rid * 1000 + t for t in range(66)]) for rid in (1, 2)
        ]
        mgr.prepare_expect_snapshot_points(requests)
        batch = ScheduledRequests()
        for request in requests:
            assert mgr.prepare_context(request)
            assert mgr.resize_context(request, num_tokens=66)
            request.context_chunk_size = 66
            request.py_mamba_inforward_snapshot_point = 64
            batch.append_context_request(request)
        mgr.prepare_resources(batch)
        rows = {rid: entry.row for rid, entry in mgr.inforward_snapshot_plan.items()}
        assert sorted(rows.values()) == [0, 1]
        slots = {rid: mgr.state_index(rid) for rid in (1, 2)}
        for layer in range(2):
            stage_ssm, stage_conv = mgr.inforward_snapshot_stage_views(layer)
            for rid in (1, 2):
                mgr.get_ssm_states(layer)[slots[rid]].fill_(1.0)
                mgr.get_conv_states(layer)[slots[rid]].fill_(1.0)
                stage_ssm[rows[rid]].fill_(10.0 * rid + layer)
                stage_conv[rows[rid]].fill_(10.0 * rid + layer)
        visit = ScheduledRequests()
        for request in reversed(requests) if reverse else requests:
            visit.append_context_request(request)
        mgr.finish_inforward_snapshots(visit)
        torch.cuda.synchronize()
        for layer in range(2):
            for rid in (1, 2):
                assert torch.all(mgr.get_ssm_states(layer)[slots[rid]] == 10.0 * rid + layer)
                assert torch.all(mgr.get_conv_states(layer)[slots[rid]] == 10.0 * rid + layer)
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_inforward_snapshot_plan_drops_a_mark_in_a_mixed_batch():
    mgr = _build_v2_inforward_snapshot_manager()
    try:
        request = _make_v2_prompt_request(1, list(range(1, 67)))
        request.expect_snapshot_points = [64]
        request.context_chunk_size = 66
        request.py_mamba_inforward_snapshot_point = 64
        batch = SimpleNamespace(context_requests=[request], generation_requests=[object()])
        mgr._inforward_snapshots.plan_batch(batch)
        assert mgr.inforward_snapshot_plan == {}
        assert request.py_mamba_inforward_snapshot_point is None
    finally:
        mgr.shutdown()


def _assert_replay_layer_cache_uses_history_size(layer_cache, history_size):
    assert layer_cache.old_x is not None
    assert layer_cache.old_B is not None
    assert layer_cache.old_dt is not None
    assert layer_cache.old_dA_cumsum is not None
    assert layer_cache.cache_buf_idx is not None
    assert layer_cache.prev_num_accepted_tokens is not None
    assert layer_cache.old_x.dim() == 5
    # Replay history has a slot per replay index, which can differ from the state slots.
    replay_cache_size = layer_cache.prev_num_accepted_tokens.shape[0]
    assert layer_cache.old_x.shape[0] == replay_cache_size
    assert layer_cache.old_B.shape[0] == replay_cache_size
    assert layer_cache.old_dt.shape[0] == replay_cache_size
    assert layer_cache.old_dA_cumsum.shape[0] == replay_cache_size
    assert layer_cache.cache_buf_idx.shape[0] == replay_cache_size
    assert layer_cache.old_x.shape[1] == 2
    assert layer_cache.old_B.shape[1] == 2
    assert layer_cache.old_dt.shape[1] == 2
    assert layer_cache.old_dA_cumsum.shape[1] == 2
    assert layer_cache.old_x.shape[2] == history_size
    assert layer_cache.old_B.shape[2] == history_size
    assert layer_cache.old_dt.shape[-1] == history_size
    assert layer_cache.old_dA_cumsum.shape[-1] == history_size


@skip_no_cuda
def test_v2_hybrid_allocates_mamba_state_and_dummy_indices():
    mgr = _build_v2_hybrid_with_mamba_layer(max_batch_size=4)
    try:
        assert mgr.local_num_mamba_layers == 1
        assert len(mgr.all_ssm_states) == 1
        assert len(mgr.all_conv_states) == 1
        assert mgr.all_ssm_states[0].shape[1:] == torch.Size([4, 8, 8])
        assert mgr.all_conv_states[0].shape[1:] == torch.Size([48, 3])
        assert mgr.get_max_resource_count() == 4
        assert mgr.blocks_in_primary_pool > 0
        assert isinstance(mgr.check_invalid_values_in_kv_cache(), bool)

        requests = mgr.add_dummy_requests([123], token_nums=[8], is_gen=False)

        assert len(requests) == 1
        indices = mgr.get_state_indices([123], [False])
        assert len(indices) == 1
        assert indices[0] >= 0
        assert mgr._request_id_to_is_dummy[123]
        assert mgr.cuda_state_indices[0].item() == indices[0]
        assert mgr.get_ssm_states(0).data_ptr() == mgr.all_ssm_states[0].data_ptr()
        assert mgr.get_conv_states(0).data_ptr() == mgr.all_conv_states[0].data_ptr()
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "nvfp4"])
def test_v2_hybrid_nvfp4_page_table_omits_ssm_block_scales(kv_cache_dtype: str) -> None:
    # "auto" keeps the user config unchanged when the checkpoint selects NVFP4.
    mgr = _build_v2_hybrid_with_mamba_layer(dtype=DataType.NVFP4, kv_cache_dtype=kv_cache_dtype)
    try:
        ssm_pool_id = mgr.impl.get_layer_group_id(LayerId(0))
        attention_pool_id = mgr.impl.get_layer_group_id(LayerId(1))

        assert torch.count_nonzero(mgr.kv_cache_pool_pointers[ssm_pool_id, :, 1]) == 0
        assert torch.count_nonzero(mgr.kv_cache_pool_pointers[attention_pool_id, :, 1]) > 0
    finally:
        mgr.shutdown()


def _mixed_precision_kv_cache_config() -> KvCacheConfig:
    """A small mixed-precision NVFP4 cache whose leading and trailing 32 tokens keep FP16."""
    return KvCacheConfig(
        max_tokens=512,
        enable_block_reuse=False,
        dtype="mixed_nvfp4_float16",
        mixed_precision_first_n=32,
        mixed_precision_last_n=32,
    )


@skip_no_cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="Mixed-precision NVFP4 KV requires Blackwell",
)
def test_v2_hybrid_mixed_precision_appends_high_group():
    """The attention layer's mixed-precision high layer comes after the SSM and attention layers.

    Disaggregated transfer gives it its own layer id.
    """
    mgr = _build_v2_hybrid_with_mamba_layer(
        dtype=DataType.HALF,
        kv_cache_config=_mixed_precision_kv_cache_config(),
    )
    try:
        # Layer 0: recurrent state, layer 1: attention, layer 2: its mixed-precision high layer.
        assert mgr.mixed_precision_high_layers == {1: 2}
        assert not mgr.is_local_recurrent_layer(2)
        assert mgr.get_buffers(0) is None
        low = mgr.get_buffers(1, mixed_precision_pool="low")
        high = mgr.get_buffers(1, mixed_precision_pool="high")
        assert low.dtype == torch.uint8
        assert high.dtype == torch.float16
        assert high.shape[1:] == (2, 32, 4, 64)
        mgr.add_dummy_requests([123], token_nums=[128], is_gen=False)
        low_pages, high_pages = mgr.get_mixed_precision_page_tables([123], 1)
        assert len(low_pages[0]) == len(high_pages[0]) == 4
        assert min(low_pages[0]) >= 0
        # The leading (sink) and trailing (window) pages are always in the mixed-precision high pool.
        assert high_pages[0][0] >= 0 and high_pages[0][-1] >= 0
        assert isinstance(mgr.check_invalid_values_in_kv_cache(), bool)
        # Model layer L -> 2L, the mixed-precision high layer of layer L -> 2L + 1.
        ids = {
            layer.local_layer_id: layer.global_layer_id
            for group in build_page_table_from_manager(mgr).layer_groups
            for layer in group.local_layers
        }
        assert ids == {0: 0, 1: 2, 2: 3}
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_supports_pure_mamba_pp_rank():
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=2,
        num_attention_layers=0,
    )
    try:
        assert mgr.local_num_mamba_layers == 1
        assert mgr.blocks_in_primary_pool == 0
        assert mgr._attention_cache_bytes_per_token() == 0
        assert len(mgr.all_ssm_states) == 1
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_metadata_supports_attention_only_pp_rank():
    mapping = Mapping(world_size=2, rank=1, tp_size=1, pp_size=2)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=1,
        mapping=mapping,
    )
    try:
        assert mgr.local_num_mamba_layers == 0
        mgr.add_dummy_requests([123], token_nums=[8], is_gen=False)

        metadata = Mamba2Metadata(max_batch_size=1, chunk_size=8)
        seq_lens = torch.tensor([8], dtype=torch.int32)
        metadata.prepare(
            (
                SimpleNamespace(
                    seq_lens=seq_lens,
                    seq_lens_cuda=seq_lens.cuda(),
                    num_contexts=1,
                    num_ctx_tokens=8,
                    kv_cache_manager=mgr,
                    request_ids=[123],
                    kv_cache_params=SimpleNamespace(
                        num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int32)
                    ),
                )
            )
        )

        assert metadata.state_indices[0].item() == 0
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_invalid_check_scans_distinct_attention_pools():
    mgr = _build_v2_hybrid_with_mamba_layer(
        num_attention_layers=2,
        num_kv_heads=[1, 2, 4],
    )
    try:
        mgr.check_invalid_values_in_kv_cache(fill_with_zero=True)
        first_attention_buffer = mgr.get_buffers(1)
        second_attention_buffer = mgr.get_buffers(2)
        assert first_attention_buffer.data_ptr() != second_attention_buffer.data_ptr()

        for buffer in (
            second_attention_buffer,
            mgr.all_ssm_states[0],
            mgr.all_conv_states[0],
        ):
            buffer.flatten()[0] = torch.nan
            assert mgr.check_invalid_values_in_kv_cache()
            assert mgr.check_invalid_values_in_kv_cache(fill_with_zero=True)
            assert not torch.isnan(buffer).any()
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_dummy_indices_keep_cuda_buffer_address():
    max_batch_size = 1
    mgr = _build_v2_hybrid_with_mamba_layer(max_batch_size=max_batch_size, enable_attention_dp=True)
    try:
        request_ids = list(range(100, 100 + max_batch_size))
        mgr.add_dummy_requests(
            request_ids,
            token_nums=[8] * max_batch_size,
            is_gen=False,
        )
        state_indices_ptr = mgr.cuda_state_indices.data_ptr()

        new_requests = mgr.add_dummy_requests(
            [ATTENTION_DP_DUMMY_REQUEST_ID], token_nums=[8], is_gen=False
        )

        assert len(new_requests) == 1
        expected_capacity = max_batch_size + mgr._num_reserved_dummy_slots
        assert mgr.cuda_state_indices.shape[0] == expected_capacity
        assert mgr._host_state_indices.shape[0] == expected_capacity
        assert mgr.cuda_state_indices.data_ptr() == state_indices_ptr
        assert (
            mgr.cuda_state_indices[0].item()
            == mgr.get_state_indices([ATTENTION_DP_DUMMY_REQUEST_ID], [False])[0]
        )
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_reserves_every_persistent_dummy_slot():
    spec_config = MTPDecodingConfig(
        max_draft_len=4,
        draft_len_schedule={1: 4, 2: 2, 3: 1},
    )
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        spec_config=spec_config,
        enable_attention_dp=True,
    )
    try:
        runtime_draft_lengths = [4, 2, 1, 0]
        cuda_graph_dummy_ids = [
            CUDA_GRAPH_DUMMY_REQUEST_ID - draft_len for draft_len in runtime_draft_lengths
        ]
        request_ids = [101, 102, 103, 104]

        assert mgr._num_reserved_dummy_slots == 5
        # The reserved dummy slots sit on top of the admission pool, whose width
        # depends on the overlap/disagg lease coefficient.
        initial_free_slots = mgr.index_mapper.num_free_slots()
        assert initial_free_slots >= len(request_ids) + 5

        assert (
            mgr.add_dummy_requests(request_ids, token_nums=[1] * len(request_ids), is_gen=False)
            is not None
        )
        for request_id, draft_len in zip(cuda_graph_dummy_ids, runtime_draft_lengths):
            assert (
                mgr.add_dummy_requests(
                    [request_id],
                    is_gen=True,
                    max_num_draft_tokens=draft_len,
                )
                is not None
            )
        assert (
            mgr.add_dummy_requests([ATTENTION_DP_DUMMY_REQUEST_ID], token_nums=[1], is_gen=False)
            is not None
        )

        all_request_ids = request_ids + cuda_graph_dummy_ids + [ATTENTION_DP_DUMMY_REQUEST_ID]
        state_indices = mgr.get_state_indices(all_request_ids, [False] * len(all_request_ids))
        assert len(set(state_indices)) == len(all_request_ids)
        assert mgr.index_mapper.num_free_slots() == initial_free_slots - len(all_request_ids)
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_free_resources_drops_stale_state_index_mapping():
    mgr = _build_v2_hybrid_with_mamba_layer()
    try:
        request = mgr.add_dummy_requests([123], token_nums=[8], is_gen=False)[0]
        request_id = request.py_request_id
        assert request_id in mgr._request_id_to_state_index
        assert request_id in mgr._request_id_to_is_dummy

        # Move state-index preparation to another request before freeing the
        # older one, as happens when an asynchronous transfer finishes late.
        mgr.add_dummy_requests([456], token_nums=[8], is_gen=False)
        mgr.free_resources(request)

        assert request_id not in mgr._request_id_to_state_index
        assert request_id not in mgr._request_id_to_is_dummy
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_uses_upstream_min_snapshot_policy():
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        enable_partial_reuse=True,
    )
    try:
        assert mgr.block_reuse_policy is BlockReusePolicy.PER_REQUEST
        assert mgr.kv_cache_config.enable_partial_reuse
        assert mgr.kv_cache_manager_py_config.commit_min_snapshot
    finally:
        mgr.shutdown()


@pytest.mark.parametrize(
    ("rank", "expected_log_count"),
    [
        (0, 1),
        (3, 0),
    ],
)
def test_v2_hybrid_debug_logs_prefix_reuse_only_on_rank_zero(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    expected_log_count: int,
) -> None:
    get_num_reusable_tokens_before_hybrid_pruning = MagicMock(return_value=96)
    get_num_reusable_tokens_before_pruning = MagicMock(return_value=112)
    kv_cache = SimpleNamespace(
        _get_num_reusable_tokens_before_hybrid_pruning=get_num_reusable_tokens_before_hybrid_pruning,
        _get_num_reusable_tokens_before_pruning=get_num_reusable_tokens_before_pruning,
        num_committed_tokens=64,
    )

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._create_kv_cache"
    )
    def create_kv_cache(
        self: KVCacheManagerV2,
        request_id: int,
        lora_task_id: int | None,
        input_tokens: "Sequence[TokenIdExt] | None",
        *,
        cache_salt: str | None = None,
        is_dummy: bool = False,
        enable_request_stats: bool = False,
        expected_prompt_length: int | None = None,
        kv_cache_retention_config: KvCacheRetentionConfig | None = None,
        custom_priority_callback: "PagePriorityCallback | None" = None,
        locality_domain_id: int | None = None,
        optional_reuse_max_backtrack: int = 0,
    ) -> SimpleNamespace:
        return kv_cache

    log_debug = MagicMock()
    monkeypatch.setattr(
        KVCacheManagerV2,
        "_create_kv_cache",
        create_kv_cache,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2.logger.debug",
        log_debug,
    )

    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.mapping = SimpleNamespace(rank=rank)
    mgr.local_num_mamba_layers = 1
    result = mgr._create_kv_cache(
        request_id=123,
        lora_task_id=None,
        input_tokens=list(range(127)),
        expected_prompt_length=127,
    )

    assert result is kv_cache
    assert log_debug.call_count == expected_log_count
    assert get_num_reusable_tokens_before_hybrid_pruning.call_count == expected_log_count
    assert get_num_reusable_tokens_before_pruning.call_count == expected_log_count
    if rank == 0:
        log_debug.assert_called_once_with(
            "[MambaHybridCacheManagerV2] prefix reuse rank=0 request_id=123 "
            "request_total_tokens=128 "
            "longest_attention_match_tokens=96 "
            "content_divergence_tokens=112 "
            "latest_recurrent_snapshot_tokens=64"
        )


@pytest.mark.parametrize(("rank", "expected_log_count"), [(0, 1), (3, 0)])
def test_v2_hybrid_logs_aggregated_recurrent_cache_status_only_on_rank_zero(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    expected_log_count: int,
) -> None:
    """Count each recurrent pool once, including checkpoints and excluding private replay."""
    first_stats = SimpleNamespace(
        iter_offload_blocks=3,
        iter_offload_bytes=300,
        iter_onboard_blocks=1,
        iter_onboard_bytes=100,
        iter_host_dropped_blocks=2,
        iter_host_dropped_bytes=200,
        primary_used_num_blocks=11,
        primary_free_num_blocks=5,
        primary_evictable_num_blocks=4,
        secondary_used_num_blocks=7,
        secondary_free_num_blocks=9,
    )
    second_stats = SimpleNamespace(
        iter_offload_blocks=2,
        iter_offload_bytes=200,
        iter_onboard_blocks=4,
        iter_onboard_bytes=400,
        iter_host_dropped_blocks=1,
        iter_host_dropped_bytes=100,
        primary_used_num_blocks=13,
        primary_free_num_blocks=6,
        primary_evictable_num_blocks=5,
        secondary_used_num_blocks=8,
        secondary_free_num_blocks=10,
    )
    report = SimpleNamespace(
        by_pool_group={
            6: SimpleNamespace(stats=first_stats),
            7: SimpleNamespace(stats=second_stats),
            8: SimpleNamespace(stats=first_stats),
        },
    )

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2.get_iteration_stats"
    )
    def get_iteration_stats(self: KVCacheManagerV2) -> SimpleNamespace:
        return report

    monkeypatch.setattr(KVCacheManagerV2, "get_iteration_stats", get_iteration_stats)
    log_debug = MagicMock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2.logger.debug",
        log_debug,
    )

    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.mapping = SimpleNamespace(rank=rank)
    mgr._region_layout = RegionLayout(
        regions=(
            Region(
                RECURRENT_STATE_REGION,
                RegionLifeCycle(AllocationUnit.REQUEST, HandOff.DECLARED_POINTS),
                (RegionLayer(0, (Plane(MambaRole.SSM_STATE, 64),)),),
            ),
            Region(
                REPLAY_STATE_REGION,
                RegionLifeCycle(AllocationUnit.REQUEST, HandOff.NEVER),
                (RegionLayer(0, (Plane(DataRole("kda_state_tok"), 64),)),),
            ),
        )
    )
    mgr._stats_life_cycle_metadata = MagicMock(
        return_value={
            life_cycle_id: KVCacheV2LifeCycleDesc(
                life_cycle_id=life_cycle_id,
                pool_group_id=pool_group_id,
                window_size=window_size,
                kind=kind,
                region=region,
            )
            for life_cycle_id, (pool_group_id, window_size, kind, region) in enumerate(
                [
                    (4, 4096, "attention", None),
                    (6, None, "ssm", None),
                    (7, None, "ssm", RECURRENT_STATE_REGION),
                    (6, None, "ssm", None),
                    (8, None, "ssm", REPLAY_STATE_REGION),
                ]
            )
        }
    )
    mgr._recurrent_evicted_blocks_total = 0
    mgr._recurrent_onboarded_blocks_total = 0
    mgr._recurrent_dropped_blocks_total = 0
    mgr._recurrent_status_logged = False
    mgr._snapshot_pruned_tokens_total = 640
    mgr._page_pruned_tokens_total = 128
    mgr._branch_snapshots_taken_total = 3
    mgr._branch_snapshots_skipped_total = {"no_divergence": 2, "already_reused": 1}

    assert mgr.get_iteration_stats() is report
    assert mgr._recurrent_evicted_blocks_total == 5
    assert mgr._recurrent_onboarded_blocks_total == 5
    assert mgr._recurrent_dropped_blocks_total == 3
    assert log_debug.call_count == expected_log_count
    if rank == 0:
        log_debug.assert_called_once_with(
            "[MambaHybridCacheManagerV2] recurrent cache status "
            "rank=0 pool_group_ids=[6, 7] "
            "evicted_recurrent_blocks=5 evicted_recurrent_bytes=500 "
            "onboarded_recurrent_blocks=5 onboarded_recurrent_bytes=500 "
            "dropped_recurrent_blocks=3 dropped_recurrent_bytes=300 "
            "total_evicted_recurrent_blocks=5 "
            "total_onboarded_recurrent_blocks=5 "
            "total_dropped_recurrent_blocks=3 "
            "gpu_used_recurrent_blocks=24 gpu_free_recurrent_blocks=11 "
            "gpu_evictable_recurrent_blocks=9 "
            "host_used_recurrent_blocks=15 host_free_recurrent_blocks=19 "
            "snapshot_pruned_tokens=640 page_pruned_tokens=128 "
            "branch_snapshots_taken=3 branch_snapshots_skipped=3 "
            "branch_snapshots_skipped_by_reason="
            "{'already_reused': 1, 'no_divergence': 2} "
            "inflight_prefix_deferrals=0 inflight_prefix_points_requested=0 "
            "inflight_prefix_points_taken=0"
        )


@skip_no_cuda
def test_v2_hybrid_preserves_per_conversation_and_disables_periodic_snapshots():
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        block_reuse_policy="per_conversation",
        periodic_snapshot_interval=64,
        additional_snapshot_offsets_from_end=[0],
    )
    try:
        assert mgr.block_reuse_policy is BlockReusePolicy.PER_CONVERSATION
        assert mgr.conversation_manager is not None
        assert mgr.kv_cache_config.mamba_state_config.periodic_snapshot_interval == 0
        assert mgr.kv_cache_manager_py_config.commit_min_snapshot
        request = SimpleNamespace(prompt_len=150, expect_snapshot_points=[])
        mgr.prepare_expect_snapshot_points([request])
        assert request.expect_snapshot_points == [150]
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_retains_configured_number_of_conversation_turns():
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        block_reuse_policy="per_conversation",
        max_num_turns=2,
        additional_snapshot_offsets_from_end=[0],
        cold_tier_offload_min_priority=50,
        host_cache_size=0,
    )
    request_a = _make_v2_conversation_request(
        1,
        list(range(64)),
        "conv-1",
        KvCacheRetentionConfig([KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 80)]),
    )
    request_b = _make_v2_conversation_request(2, list(range(100, 164)), "conv-1")
    # Use fresh conversation IDs so probes query the shared prefix cache
    # without altering conv-1's retained-turn accounting.
    # Probe one token past the exact SSM snapshots committed at token 64.
    request_a_probe = _make_v2_conversation_request(3, list(range(65)), "conv-2")
    request_b_probe = _make_v2_conversation_request(4, list(range(100, 165)), "conv-3")
    request_c = _make_v2_conversation_request(5, list(range(200, 264)), "conv-1")
    request_a_after_eviction = _make_v2_conversation_request(6, list(range(65)), "conv-4")
    request_b_after_eviction = _make_v2_conversation_request(7, list(range(100, 165)), "conv-5")
    requests = [
        request_a,
        request_b,
        request_a_probe,
        request_b_probe,
        request_c,
        request_a_after_eviction,
        request_b_after_eviction,
    ]

    def assert_reused_state(request: LlmRequest, value: int) -> None:
        state_index = mgr.get_state_indices([request.py_request_id], [False])[0]
        # Reuse preserves payloads even when cache offload/onboard moves their slots.
        for buffer in (*mgr.all_ssm_states, *mgr.all_conv_states):
            torch.testing.assert_close(
                buffer[state_index], torch.full_like(buffer[state_index], value), rtol=0, atol=0
            )

    try:
        _run_v2_hybrid_context(mgr, request_a, state_value=1)
        cache_a = mgr.kv_cache_map[request_a.py_request_id]
        attention_group = mgr.impl.get_layer_group_id(1)
        priorities = cache_a.get_page_priorities(attention_group)
        assert priorities and set(priorities) == {80}
        assert mgr.impl.init_config.cold_tier_offload_min_priority == 50
        assert not mgr.can_evict
        assert mgr.prefetch_for_context_tokens([request_a]) is True
        mgr.free_resources(request_a)
        _run_v2_hybrid_context(mgr, request_b, state_value=2)
        mgr.free_resources(request_b)

        mgr.prepare_expect_snapshot_points([request_a_probe])
        assert mgr.prepare_context(request_a_probe)
        probe_batch = ScheduledRequests()
        probe_batch.append_context_request(request_a_probe)
        mgr.prepare_resources(probe_batch)
        assert request_a_probe.prepopulated_prompt_len == request_a_probe.prompt_len - 1
        assert_reused_state(request_a_probe, 1)
        mgr.free_resources(request_a_probe)

        mgr.prepare_expect_snapshot_points([request_b_probe])
        assert mgr.prepare_context(request_b_probe)
        probe_batch = ScheduledRequests()
        probe_batch.append_context_request(request_b_probe)
        mgr.prepare_resources(probe_batch)
        assert request_b_probe.prepopulated_prompt_len == request_b_probe.prompt_len - 1
        assert_reused_state(request_b_probe, 2)
        mgr.free_resources(request_b_probe)

        _run_v2_hybrid_context(mgr, request_c, state_value=3)
        mgr.free_resources(request_c)

        mgr.prepare_expect_snapshot_points([request_a_after_eviction])
        assert mgr.prepare_context(request_a_after_eviction)
        assert request_a_after_eviction.prepopulated_prompt_len == 0

        mgr.prepare_expect_snapshot_points([request_b_after_eviction])
        assert mgr.prepare_context(request_b_after_eviction)
        probe_batch = ScheduledRequests()
        probe_batch.append_context_request(request_b_after_eviction)
        mgr.prepare_resources(probe_batch)
        assert (
            request_b_after_eviction.prepopulated_prompt_len
            == request_b_after_eviction.prompt_len - 1
        )
        assert_reused_state(request_b_after_eviction, 2)
    finally:
        for request in requests:
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("enable_block_reuse", [False, True])
def test_v2_hybrid_shares_an_inflight_prefix_without_branch_snapshots(enable_block_reuse):
    """The recurrent manager snapshots a prefilling request where a waiting
    request asks, so it needs neither block_reuse_config.enable_branch_snapshot
    nor a reuse policy that commits every chunk. An attention-only SWA cache
    with scratch reuse and branch snapshots off cannot (see
    test_kv_cache_v2_inflight_prefix.py)."""
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=enable_block_reuse,
        enable_branch_snapshot=False,
        enable_swa_scratch_reuse=True,
    )
    try:
        assert mgr.can_share_inflight_prefix is enable_block_reuse
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_waiter_points_after_history_advanced_commit():
    """Two waiters ask a prefilling owner for snapshots after its history passed
    its committed tokens. commit_min_snapshot accepts a commit only if it starts
    or ends at history_length, so each commit must still meet that."""
    mgr = _build_v2_hybrid_with_mamba_layer(enable_block_reuse=True)
    owner = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=list(range(100)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    probes = [
        LlmRequest(
            request_id=2 + i,
            max_new_tokens=1,
            input_tokens=list(range(shared)) + [1000],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        for i, shared in enumerate((64, 96))
    ]

    def run_chunk(end: int) -> None:
        mgr.prepare_expect_snapshot_points([owner])
        assert mgr.prepare_context(owner)
        assert mgr.resize_context(owner, num_tokens=end - owner.context_current_position)
        batch = ScheduledRequests()
        batch.append_context_request(owner)
        mgr.prepare_resources(batch)
        owner.context_current_position = end
        mgr.update_context_resources(batch)

    try:
        assert mgr.block_reuse_policy is BlockReusePolicy.PER_REQUEST
        run_chunk(32)
        kv_cache = mgr.kv_cache_map[owner.py_request_id]
        # No snapshot point is pending, so history follows the context.
        assert (kv_cache.num_committed_tokens, kv_cache.history_length) == (0, 32)

        assert mgr.request_prefix_snapshot(owner, 64)
        assert mgr.request_prefix_snapshot(owner, 96)
        run_chunk(64)
        assert (kv_cache.num_committed_tokens, kv_cache.history_length) == (64, 64)
        run_chunk(96)
        assert (kv_cache.num_committed_tokens, kv_cache.history_length) == (96, 96)
        run_chunk(100)
        assert kv_cache.num_committed_tokens == 96

        # Both waiters reuse their whole shared prefix.
        for probe, shared in zip(probes, (64, 96)):
            mgr.prepare_expect_snapshot_points([probe])
            assert mgr.prepare_context(probe)
            batch = ScheduledRequests()
            batch.append_context_request(probe)
            mgr.prepare_resources(batch)
            assert probe.prepopulated_prompt_len == shared
            mgr.free_resources(probe)
    finally:
        for request in (owner, *probes):
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


def _is_recurrent(life_cycle) -> bool:
    return not isinstance(life_cycle, AttnLifeCycle)


def _recurrent_state_lowest(_ordinal: int, life_cycle) -> int:
    """Lowest eviction priority for recurrent-state pages, the default for attention pages."""
    return PAGE_PRIORITY_MIN if _is_recurrent(life_cycle) else PAGE_PRIORITY_DEFAULT


class _ShortPromptStateLowest(MambaHybridCacheManagerV2):
    """Commits the recurrent-state pages of prompts shorter than 48 tokens at the lowest priority."""

    def _context_priority_callback(self, req):
        return _recurrent_state_lowest if req.prompt_len < 48 else None


@skip_no_cuda
def test_v2_hybrid_context_priority_callback_reaches_backend():
    """A subclass's callback is asked for both the recurrent-state and the attention pages."""
    calls = []

    def recording_callback(ordinal, life_cycle):
        priority = _recurrent_state_lowest(ordinal, life_cycle)
        calls.append((_is_recurrent(life_cycle), priority))
        return priority

    class _Recording(MambaHybridCacheManagerV2):
        def _context_priority_callback(self, req):
            return recording_callback if req.prompt_len < 48 else None

    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        block_reuse_policy="per_conversation",
        additional_snapshot_offsets_from_end=[0],
        model_manager_cls=_Recording,
    )
    long = _make_v2_conversation_request(1, [1] + list(range(100, 163)), "conv-1")
    short = _make_v2_conversation_request(2, [2] + list(range(100, 131)), "conv-2")
    try:
        _run_v2_hybrid_context(mgr, long)
        mgr.free_resources(long)
        assert calls == []

        _run_v2_hybrid_context(mgr, short)
        mgr.free_resources(short)
        assert (True, PAGE_PRIORITY_MIN) in calls
        assert (False, PAGE_PRIORITY_DEFAULT) in calls
        assert set(calls) <= {(True, PAGE_PRIORITY_MIN), (False, PAGE_PRIORITY_DEFAULT)}
    finally:
        for request in (long, short):
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


def _has_prompt_end_snapshot(mgr: MambaHybridCacheManagerV2, tokens: list[int]) -> bool:
    """Whether the radix tree holds the recurrent-state snapshot at the end of ``tokens``."""
    ssm_life_cycle = _introspection.ssm_life_cycle_id(mgr.impl)
    num_tokens, pages = _introspection.reuse_match_pages(
        mgr.impl, ReuseScope(lora_id=None, salt=None), tokens, ssm_life_cycle
    )
    last_block = (len(tokens) - 1) // mgr.tokens_per_block
    return num_tokens >= len(tokens) and len(pages) > last_block and pages[last_block] is not None


@skip_no_cuda
@pytest.mark.parametrize("demote_short_prompts", [False, True])
def test_v2_hybrid_short_prompt_snapshot_eviction_order(demote_short_prompts):
    """Short-prompt snapshots go before older long-prompt ones once demoted; plain LRU otherwise."""
    # Large recurrent states (4 layers of 256 heads) make the recurrent-state
    # pool, not the attention pool, the one that evicts.
    mgr = _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=4,
        mamba_num_heads=256,
        enable_block_reuse=True,
        block_reuse_policy="per_conversation",
        max_num_turns=3,
        additional_snapshot_offsets_from_end=[0],
        model_manager_cls=_ShortPromptStateLowest if demote_short_prompts else None,
    )
    old_long_tokens = [1] + list(range(100, 163))
    short_tokens = [2] + list(range(100, 131))
    requests = [
        _make_v2_conversation_request(1, old_long_tokens, "conv-1"),
        _make_v2_conversation_request(2, short_tokens, "conv-2"),
    ]
    try:
        for request in requests:
            _run_v2_hybrid_context(mgr, request)
            mgr.free_resources(request)
        assert _has_prompt_end_snapshot(mgr, old_long_tokens)
        assert _has_prompt_end_snapshot(mgr, short_tokens)

        for request_id in range(3, 256):
            request = _make_v2_conversation_request(
                request_id, [request_id] + list(range(100, 163)), f"conv-{request_id}"
            )
            requests.append(request)
            _run_v2_hybrid_context(mgr, request)
            mgr.free_resources(request)
            old_long_kept = _has_prompt_end_snapshot(mgr, old_long_tokens)
            short_kept = _has_prompt_end_snapshot(mgr, short_tokens)
            if not (old_long_kept and short_kept):
                break
        else:
            pytest.fail("the recurrent-state pool never evicted a snapshot")

        if demote_short_prompts:
            assert old_long_kept and not short_kept
        else:
            assert short_kept and not old_long_kept
    finally:
        for request in requests:
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


def _branch_snapshot_manager(
    enable_branch_snapshot=True,
    enable_block_reuse=True,
    tokens_per_block=32,
    local_num_mamba_layers=1,
    periodic_snapshot_interval=0,
    additional_snapshot_offsets_from_end=None,
    dkv_size: int = 1,
):
    """Bare V2 hybrid manager carrying only what branch snapshotting reads."""
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = enable_block_reuse
    mgr.tokens_per_block = tokens_per_block
    mgr._ledger_tokens_per_block = tokens_per_block * dkv_size
    if dkv_size > 1:
        mgr.dkv = Dkv(dkv_size, 0, tokens_per_block, lambda obj: [obj] * dkv_size)
    mgr.local_num_mamba_layers = local_num_mamba_layers
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=enable_block_reuse,
        block_reuse_config=BlockReuseConfig(enable_branch_snapshot=enable_branch_snapshot),
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=periodic_snapshot_interval,
            additional_snapshot_offsets_from_end=list(additional_snapshot_offsets_from_end or []),
        ),
    )
    mgr._branch_snapshot_points = {}
    mgr._context_fork_hints = {}
    mgr._snapshot_pruned_tokens_total = 0
    mgr._page_pruned_tokens_total = 0
    mgr._branch_snapshots_taken_total = 0
    mgr._branch_snapshots_skipped_total = {}
    return mgr


def _fake_reuse_match(divergence, hybrid=None, reused=0):
    """Stand-in for a _KVCache exposing only the reuse-depth diagnostics."""
    return SimpleNamespace(
        _get_num_reusable_tokens_before_pruning=lambda: divergence,
        _get_num_reusable_tokens_before_hybrid_pruning=lambda: (
            divergence if hybrid is None else hybrid
        ),
        num_committed_tokens=reused,
    )


def _fake_context_request(
    rid=1,
    prompt_len=256,
    context_current_position=0,
    is_dummy_request=False,
    expect_snapshot_points=None,
    is_disagg_generation_init_state=False,
):
    return make_llm_request_stub(
        py_request_id=rid,
        prompt_len=prompt_len,
        context_current_position=context_current_position,
        is_dummy_request=is_dummy_request,
        is_disagg_generation_init_state=is_disagg_generation_init_state,
        expect_snapshot_points=list(expect_snapshot_points or []),
    )


def test_branch_snapshot_uses_divergence_depth_not_page_pruned_depth():
    """The point tracks content divergence, not how far pages happen to survive.

    Attention pages have been evicted back to 64, but the fork is at 192. This
    request re-prefills through 192 either way, so snapshotting there is what
    lets a later sibling reuse the whole shared prefix.
    """
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, context_current_position=64)
    kv_cache = _fake_reuse_match(divergence=192, hybrid=64, reused=64)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._branch_snapshot_points == {1: 192}
    assert request.expect_snapshot_points == [192, 256]
    assert mgr._branch_snapshots_taken_total == 0
    assert mgr._branch_snapshots_skipped_total == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "ranks, fork, reused, expected, skip_reason",
    [
        (1, 200, 0, [192, 512], None),
        (2, 200, 0, [128, 512], None),
        (2, 256, 0, [256, 512], None),
        (2, 100, 0, [], "aligned_to_zero"),
        (2, 200, 128, [], "already_reused"),
    ],
)
def test_branch_snapshot_point_is_aligned_down_to_tokens_per_block(
    ranks: int, fork: int, reused: int, expected: list[int], skip_reason: str | None
) -> None:
    mgr = _branch_snapshot_manager(tokens_per_block=64, dkv_size=ranks)
    request = _fake_context_request(prompt_len=512)
    kv_cache = _fake_reuse_match(divergence=fork, reused=reused)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=511)

    assert request.expect_snapshot_points == expected
    assert mgr._branch_snapshot_points == ({1: expected[0]} if expected else {})
    assert mgr._branch_snapshots_skipped_total == ({skip_reason: 1} if skip_reason else {})


@pytest.mark.cpu_only
def test_dkv_periodic_snapshots_use_whole_ledger_blocks() -> None:
    mgr = _branch_snapshot_manager(tokens_per_block=64, dkv_size=2, periodic_snapshot_interval=96)
    request = _fake_context_request(prompt_len=512)
    mgr.prepare_expect_snapshot_points([request])
    assert request.expect_snapshot_points == [128, 256, 384]


@pytest.mark.cpu_only
def test_dkv_waiter_needs_a_complete_block_ahead_of_the_owner() -> None:
    mgr = _branch_snapshot_manager(tokens_per_block=64, dkv_size=2)
    mgr.kv_cache_map = {}
    owner = _fake_context_request(prompt_len=512)
    assert not mgr.request_prefix_snapshot(owner, 100)
    assert mgr.request_prefix_snapshot(owner, 200)
    assert owner.expect_snapshot_points == [128]
    owner.context_current_position = 140
    assert not mgr.request_prefix_snapshot(owner, 200)


def test_branch_snapshot_skipped_when_whole_lookup_matched():
    """No fork: the request duplicates a cached prefix end to end."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, context_current_position=255)
    kv_cache = _fake_reuse_match(divergence=255, reused=255)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._branch_snapshot_points == {}
    assert mgr._branch_snapshots_taken_total == 0
    assert mgr._branch_snapshots_skipped_total == {"no_divergence": 1}


def test_branch_snapshot_skipped_when_reuse_already_reached_the_fork():
    """Reuse got there, so a snapshot at that depth already exists."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, context_current_position=96)
    kv_cache = _fake_reuse_match(divergence=100, hybrid=100, reused=96)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._branch_snapshot_points == {}
    assert mgr._branch_snapshots_skipped_total == {"already_reused": 1}


def test_branch_snapshot_uses_a_paired_fork_hidden_by_the_claim():
    """A paired claim at the last snapshot ends the lookup before the fork.

    The capped lookup matched all 64 tokens it was given, which on its own
    reads as no fork. The attention-only draft pool matched through 192, where
    the prompt leaves the tree, so that is where a sibling can resume.
    """
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, context_current_position=64)
    kv_cache = _fake_reuse_match(divergence=64, reused=64)

    mgr.note_context_fork(request, 192)
    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=64)

    assert mgr._branch_snapshot_points == {1: 192}
    assert request.expect_snapshot_points == [192, 256]
    assert mgr._context_fork_hints == {}
    assert mgr._branch_snapshots_skipped_total == {}


def test_branch_snapshot_ignores_a_paired_fork_within_a_block_of_the_reuse():
    """An append resumes from the end-offset snapshot of the turn it extends.

    Its fork, where that turn's prompt ended, lies less than a block past the
    snapshot, so a point there would add a prefill chunk for almost no reuse.
    """
    mgr = _branch_snapshot_manager(tokens_per_block=64)
    request = _fake_context_request(prompt_len=512, context_current_position=392)
    kv_cache = _fake_reuse_match(divergence=392, reused=392)

    mgr.note_context_fork(request, 450)
    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=392)

    assert mgr._branch_snapshot_points == {}
    assert mgr._context_fork_hints == {}
    assert mgr._branch_snapshots_skipped_total == {"no_divergence": 1}


def test_branch_snapshot_uses_cache_depth_before_request_cursor_is_rewound():
    """A shallower retry must apply points hidden by the stale request cursor."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, context_current_position=192)
    kv_cache = _fake_reuse_match(divergence=128, reused=64)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert request.context_current_position == 192
    assert request.expect_snapshot_points == [128, 256]
    assert mgr._branch_snapshot_points == {1: 128}
    assert mgr._branch_snapshots_skipped_total == {}


def test_branch_snapshot_reapplies_after_resume_retry_with_stale_cursor():
    """A saved point must survive a failed resume and existing-cache retry."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, context_current_position=192)
    kv_cache = _fake_reuse_match(divergence=128, reused=64)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    request.expect_snapshot_points = []
    mgr._apply_branch_snapshot_point(request)
    assert request.expect_snapshot_points == [256]

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=None)

    assert request.context_current_position == 192
    assert request.expect_snapshot_points == [128, 256]
    assert mgr._branch_snapshot_points == {1: 128}
    assert mgr._branch_snapshots_skipped_total == {"no_fresh_match": 1}


def test_branch_snapshot_skipped_at_or_after_the_prompt_end():
    """The prompt end is snapshotted unconditionally, so this adds nothing."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=128)
    kv_cache = _fake_reuse_match(divergence=130)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._branch_snapshot_points == {}
    assert mgr._branch_snapshots_skipped_total == {"at_prompt_end": 1}


def test_branch_snapshot_skipped_when_divergence_aligns_away_to_zero():
    mgr = _branch_snapshot_manager(tokens_per_block=32)
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=20)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._branch_snapshot_points == {}
    assert mgr._branch_snapshots_skipped_total == {"aligned_to_zero": 1}


def test_branch_snapshot_skipped_without_a_fresh_match():
    """A resumed cache was never matched, so it has no divergence depth."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request()
    kv_cache = _fake_reuse_match(divergence=192)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=None)

    assert mgr._branch_snapshot_points == {}
    assert mgr._branch_snapshots_skipped_total == {"no_fresh_match": 1}


def test_branch_snapshot_is_inert_when_the_flag_is_off():
    mgr = _branch_snapshot_manager(enable_branch_snapshot=False)
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192, hybrid=64, reused=64)

    mgr.note_context_fork(request, 192)
    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    mgr.prepare_expect_snapshot_points([request])

    assert mgr._branch_snapshot_points == {}
    assert mgr._context_fork_hints == {}
    assert mgr._branch_snapshots_taken_total == 0
    assert mgr._branch_snapshots_skipped_total == {}
    assert mgr._snapshot_pruned_tokens_total == 0
    assert mgr._page_pruned_tokens_total == 0
    # No prompt-end point either: the flag is what turns that on.
    assert request.expect_snapshot_points == []


def test_branch_snapshot_points_match_on_attention_only_pp_rank():
    mamba_mgr = _branch_snapshot_manager(local_num_mamba_layers=1)
    attention_mgr = _branch_snapshot_manager(local_num_mamba_layers=0)
    mamba_request = _fake_context_request(prompt_len=256)
    attention_request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192, hybrid=64, reused=64)

    mamba_mgr._record_branch_snapshot_point(mamba_request, kv_cache, num_lookup_tokens=255)
    attention_mgr._record_branch_snapshot_point(attention_request, kv_cache, num_lookup_tokens=255)

    assert mamba_request.expect_snapshot_points == [192, 256]
    assert attention_request.expect_snapshot_points == [192, 256]
    assert mamba_mgr._branch_snapshot_points == attention_mgr._branch_snapshot_points
    assert mamba_mgr._page_pruned_tokens_total == 192 - 64
    assert attention_mgr._snapshot_pruned_tokens_total == 0
    assert attention_mgr._page_pruned_tokens_total == 0


# A disagg generation request receives its prompt state and never prefills here.
@pytest.mark.parametrize("flag", ["is_dummy_request", "is_disagg_generation_init_state"])
def test_branch_snapshot_skipped_for_requests_without_prefill(flag):
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256, **{flag: True})
    kv_cache = _fake_reuse_match(divergence=192, hybrid=64, reused=64)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._branch_snapshot_points == {}
    assert request.expect_snapshot_points == []
    assert mgr._branch_snapshots_taken_total == 0
    assert mgr._branch_snapshots_skipped_total == {}
    assert mgr._snapshot_pruned_tokens_total == 0


def test_branch_snapshot_point_survives_a_second_scheduler_pass():
    """prepare_expect_snapshot_points overwrites the list on every pass."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    assert request.expect_snapshot_points == [192, 256]

    mgr.prepare_expect_snapshot_points([request])
    assert request.expect_snapshot_points == [192, 256]

    mgr.prepare_expect_snapshot_points([request])
    assert request.expect_snapshot_points == [192, 256]


def test_branch_snapshot_drops_the_point_once_prefill_passes_it():
    """Past the fork, the point is no longer a reachable chunk boundary."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    request.context_current_position = 192

    mgr.prepare_expect_snapshot_points([request])

    assert request.expect_snapshot_points == [256]
    assert mgr._branch_snapshots_taken_total == 0


def test_branch_snapshot_taken_counts_successful_commit_once():
    mgr = _branch_snapshot_manager()
    mgr.is_draft = False
    mgr._augment_tokens_for_block_reuse = lambda tokens, request, start, end: tokens[start:end]
    request = _fake_context_request(prompt_len=256, context_current_position=64)
    request.context_remaining_length = 192
    request.get_tokens_view = lambda beam_idx: list(range(256))
    kv_cache = _fake_reuse_match(divergence=192, hybrid=64, reused=64)

    def commit(tokens):
        kv_cache.num_committed_tokens += len(tokens)

    kv_cache.commit = MagicMock(side_effect=commit)
    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    assert mgr._branch_snapshots_taken_total == 0

    request.context_current_position = 192
    request.context_remaining_length = 64
    mgr.try_commit_blocks(request, kv_cache)
    mgr.try_commit_blocks(request, kv_cache)

    kv_cache.commit.assert_called_once_with(list(range(64, 192)))
    assert mgr._branch_snapshots_taken_total == 1


def test_branch_snapshot_adds_prompt_end_without_configured_placement():
    """Keep branch snapshots usable when no baseline placement is configured.

    A branch point below the prompt end must not become the maximum, or the
    feature would stop committing at the branch point.
    """
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert max(request.expect_snapshot_points) == request.prompt_len


def test_branch_snapshot_preserves_configured_nonzero_end_offset():
    """Do not replace a same-block recurrent checkpoint before prompt end."""
    mgr = _branch_snapshot_manager(
        tokens_per_block=64,
        additional_snapshot_offsets_from_end=[2],
    )
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192)

    mgr.prepare_expect_snapshot_points([request])
    assert request.expect_snapshot_points == [254]

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    assert request.expect_snapshot_points == [192, 254]

    mgr.prepare_expect_snapshot_points([request])
    assert request.expect_snapshot_points == [192, 254]


def test_branch_snapshot_points_stay_sorted_and_deduplicated():
    mgr = _branch_snapshot_manager(
        periodic_snapshot_interval=64,
        additional_snapshot_offsets_from_end=[0, 64],
    )
    # 192 coincides with both a periodic point and prompt_len - 64.
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)
    mgr.prepare_expect_snapshot_points([request])

    assert request.expect_snapshot_points == [64, 128, 192, 256]


def test_branch_snapshot_counters_separate_snapshot_loss_from_page_loss():
    """The two losses need different fixes, so they are counted apart."""
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(rid=5, prompt_len=1024)
    kv_cache = _fake_reuse_match(divergence=512, hybrid=320, reused=128)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=1023)

    # Matched in attention but pruned for want of a snapshot.
    assert mgr._snapshot_pruned_tokens_total == 320 - 128
    # Shared content whose attention pages were already evicted.
    assert mgr._page_pruned_tokens_total == 512 - 320


def test_branch_snapshot_counters_are_zero_when_nothing_was_pruned():
    mgr = _branch_snapshot_manager()
    request = _fake_context_request(prompt_len=256)
    kv_cache = _fake_reuse_match(divergence=192, hybrid=192, reused=192)

    mgr._record_branch_snapshot_point(request, kv_cache, num_lookup_tokens=255)

    assert mgr._snapshot_pruned_tokens_total == 0
    assert mgr._page_pruned_tokens_total == 0


def test_branch_snapshot_counters_accumulate_across_requests():
    mgr = _branch_snapshot_manager()
    for rid in (1, 2, 3):
        request = _fake_context_request(rid=rid, prompt_len=1024)
        mgr._record_branch_snapshot_point(
            request,
            _fake_reuse_match(divergence=512, hybrid=320, reused=128),
            num_lookup_tokens=1023,
        )

    assert mgr._branch_snapshots_taken_total == 0
    assert mgr._snapshot_pruned_tokens_total == 3 * (320 - 128)
    assert mgr._page_pruned_tokens_total == 3 * (512 - 320)
    assert mgr._branch_snapshot_points == {1: 512, 2: 512, 3: 512}


@skip_no_cuda
def test_branch_snapshot_entry_is_released_with_the_request():
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        additional_snapshot_offsets_from_end=[0],
        enable_branch_snapshot=True,
    )
    try:
        assert mgr.kv_cache_config.block_reuse_config.enable_branch_snapshot
        request = _fake_context_request(rid=11, prompt_len=128)
        mgr._record_branch_snapshot_point(
            request, _fake_reuse_match(divergence=64), num_lookup_tokens=127
        )
        assert mgr._branch_snapshot_points == {11: 64}

        mgr.free_resources(request)
        assert mgr._branch_snapshot_points == {}
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_branch_snapshot_table_is_cleared_on_shutdown():
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        enable_branch_snapshot=True,
    )
    request = _fake_context_request(rid=12, prompt_len=128)
    mgr._record_branch_snapshot_point(
        request, _fake_reuse_match(divergence=64), num_lookup_tokens=127
    )
    assert mgr._branch_snapshot_points == {12: 64}

    mgr.shutdown()
    assert mgr._branch_snapshot_points == {}


@skip_no_cuda
def test_branch_snapshot_coexists_with_per_conversation_and_zero_interval():
    """The flag is orthogonal to periodic snapshots, which stay disabled here."""
    mgr = _build_v2_hybrid_with_mamba_layer(
        enable_block_reuse=True,
        block_reuse_policy="per_conversation",
        periodic_snapshot_interval=64,
        additional_snapshot_offsets_from_end=[0],
        enable_branch_snapshot=True,
    )
    try:
        assert mgr.block_reuse_policy is BlockReusePolicy.PER_CONVERSATION
        assert mgr.kv_cache_config.mamba_state_config.periodic_snapshot_interval == 0
        assert mgr.kv_cache_config.block_reuse_config.enable_branch_snapshot
        assert mgr.tokens_per_block == 32

        request = _fake_context_request(rid=13, prompt_len=150)
        mgr._record_branch_snapshot_point(
            request, _fake_reuse_match(divergence=100), num_lookup_tokens=149
        )
        # 100 aligns down to 96 on a 32-token block.
        assert request.expect_snapshot_points == [96, 150]
    finally:
        mgr.shutdown()


def test_v2_hybrid_saves_conversation_plan_only_after_final_context_chunk():
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = True
    mgr.is_draft = False
    mgr.local_num_mamba_layers = 1
    mgr._branch_snapshot_points = {}
    mgr._branch_snapshots_taken_total = 0
    mgr.block_reuse_policy = BlockReusePolicy.PER_CONVERSATION
    events = []
    mgr._augment_tokens_for_block_reuse = lambda tokens, request, start, end: list(
        tokens[start:end]
    )
    mgr._mark_context_position_as_history = MagicMock()
    mgr.conversation_manager = MagicMock()
    mgr.conversation_manager.save_drop_plan.side_effect = lambda request, kv_cache: events.append(
        "save"
    )

    request = _make_v2_prompt_request(7, list(range(128)))
    request.state = LlmRequestState.CONTEXT_INIT
    request.context_current_position = 128
    request.context_chunk_size = 0
    request.expect_snapshot_points = [128]
    kv_cache = SimpleNamespace(
        is_active=True,
        num_committed_tokens=0,
        resize=MagicMock(return_value=True),
        enable_swa_scratch_reuse=True,
    )

    def commit(tokens):
        events.append("commit")
        kv_cache.num_committed_tokens += len(tokens)

    kv_cache.commit = MagicMock(side_effect=commit)
    kv_cache.stop_committing = MagicMock(side_effect=lambda: events.append("stop"))
    mgr.kv_cache_map = {request.py_request_id: kv_cache}
    batch = ScheduledRequests()
    batch.append_context_request(request)

    mgr.update_context_resources(batch)

    kv_cache.commit.assert_called_once_with(list(range(128)))
    kv_cache.stop_committing.assert_called_once_with()
    mgr.conversation_manager.save_drop_plan.assert_called_once_with(request, kv_cache)
    assert events == ["commit", "stop", "save"]
    assert not kv_cache.enable_swa_scratch_reuse


@skip_no_cuda
@pytest.mark.parametrize("restore_mode", [None, RestoreMode.NONE])
def test_v2_hybrid_mamba_state_views_use_logical_slots(restore_mode):
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4, num_mamba_layers=2, host_cache_size=16 << 20
    )
    try:
        assert len(mgr.all_ssm_states) == 2
        assert len(mgr.all_conv_states) == 2

        ssm_slots = mgr.all_ssm_states[0].shape[0]
        conv_slots = mgr.all_conv_states[0].shape[0]
        assert all(t.shape[0] == ssm_slots for t in mgr.all_ssm_states)
        assert all(t.shape[0] == conv_slots for t in mgr.all_conv_states)
        assert ssm_slots == conv_slots

        local_layer_ids = [mgr.layer_offsets[layer_id] for layer_id in mgr.mamba_pp_layers]
        for local_layer_idx, ssm_state, conv_state in zip(
            local_layer_ids, mgr.all_ssm_states, mgr.all_conv_states
        ):
            layer_id = LayerId(local_layer_idx)
            ssm_scale = mgr.impl.get_page_index_scale(layer_id, MambaRole.SSM_STATE)
            conv_scale = mgr.impl.get_page_index_scale(layer_id, MambaRole.CONV_STATE)
            assert ssm_state.stride(0) == ssm_state[0].numel() * ssm_scale
            assert conv_state.stride(0) == conv_state[0].numel() * conv_scale
            assert (
                ssm_state.shape[0]
                == (
                    mgr.impl.get_page_index_upper_bound(layer_id, MambaRole.SSM_STATE)
                    + ssm_scale
                    - 1
                )
                // ssm_scale
            )
            assert (
                conv_state.shape[0]
                == (
                    mgr.impl.get_page_index_upper_bound(layer_id, MambaRole.CONV_STATE)
                    + conv_scale
                    - 1
                )
                // conv_scale
            )

        hole = mgr.add_dummy_requests([122], token_nums=[8], is_gen=False)[0]
        mgr.add_dummy_requests([123, 456], token_nums=[8, 8], is_gen=False)
        mgr.free_resources(hole)
        indices = mgr.get_state_indices([123, 456], [False, False])
        assert all(0 <= index < ssm_slots for index in indices)
        if restore_mode is not None:
            mgr.release_memory(restore_mode)
            mgr.materialize_memory()
            restored = mgr.get_state_indices([123, 456], [False, False])
            # The freed hole forces ordinary allocation onto different slots.
            assert restored != indices
            assert restored == [
                mgr.kv_cache_map[rid].get_ssm_block_base_index(mgr.ssm_layer_group_id)
                for rid in (123, 456)
            ]
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_swa_scratch_keeps_ssm_placeholder_rows():
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        enable_swa_scratch_reuse=True,
    )
    try:
        request_id = 123
        mgr.add_dummy_requests([request_id], token_nums=[8], is_gen=False)
        block_offsets = torch.zeros(
            mgr.num_attention_op_pools,
            1,
            2,
            mgr.max_blocks_per_seq,
            dtype=torch.int32,
            device="cuda",
        )

        mgr.copy_batch_block_offsets(
            block_offsets,
            [request_id],
            beam_width=1,
            num_contexts=1,
            num_seqs=1,
        )
        torch.cuda.synchronize()

        assert mgr.num_attention_op_pools == mgr.num_local_layers
        assert mgr.kv_cache_pool_mapping.shape[0] == mgr.num_local_layers
        assert mgr.kv_cache_pool_pointers[0, 0].item() != 0
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_disagg_page_table_preserves_lifecycle_indices():
    mgr = _build_v2_hybrid_with_mamba_layer(max_batch_size=4, num_mamba_layers=2)
    try:
        page_table = build_page_table_from_manager(mgr)

        assert len(page_table.layer_groups) == len(mgr.impl.layer_grouping)
        assert isinstance(page_table.layer_groups[0], MambaLayerGroup)
        assert isinstance(page_table.layer_groups[1], AttentionLayerGroup)

        requests = mgr.add_dummy_requests([123], token_nums=[64], is_gen=False)
        assert len(requests) == 1
        attention_blocks = list(
            mgr.kv_cache_map[123].get_aggregated_page_indices(1, valid_only=True)
        )
        assert attention_blocks
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_private_ssm_buffer_uses_buffer_group_lookups():
    """A request-private region on the Mamba layers splits each of them across two layer groups. The manager resolves
    the recurrent-state group through the SSM_STATE buffer, describes the private group by its own role, and leaves
    the private group, whose role the manager excludes, out of the disaggregated transfer."""
    from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy

    private_role = DataRole("private_scratch")

    class PrivateBufferManager(NemotronHybridCacheManager):
        def get_disagg_ignored_roles(self):
            return super().get_disagg_ignored_roles() | {private_role}

        def _region_providers(self):
            return (*super()._region_providers(), self)

        def declare_regions(self):
            return [
                Region(
                    "private_scratch",
                    RegionLifeCycle(AllocationUnit.REQUEST, HandOff.NEVER),
                    tuple(
                        RegionLayer(self.layer_offsets[layer_id], (Plane(private_role, 256),))
                        for layer_id in self.mamba_pp_layers
                    ),
                ),
            ]

    mgr = _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=2, model_manager_cls=PrivateBufferManager
    )
    try:
        required = int(mgr.impl.get_buffer_group_id(LayerId(0), MambaRole.SSM_STATE))
        private = int(mgr.impl.get_buffer_group_id(LayerId(0), private_role))
        attention = int(mgr.impl.get_layer_group_id(LayerId(2)))
        assert len({required, private, attention}) == 3
        assert mgr.get_region_group_ids("private_scratch") == (private,)
        assert mgr.region_layout.owner(1, private_role).name == "private_scratch"
        assert mgr.region_layout.owner(1, MambaRole.SSM_STATE) is None
        assert mgr.ssm_layer_group_id == required
        assert int(mgr.impl.get_buffer_group_id(LayerId(1), MambaRole.CONV_STATE)) == required
        with pytest.raises(RuntimeError, match="layer groups"):
            mgr.impl.get_layer_group_id(LayerId(0))
        assert mgr.num_pools == len(mgr.impl.buffer_grouping)
        assert sorted(mgr._layer_ids_by_group[private]) == [0, 1]
        assert mgr._get_pool_roles(required) == (MambaRole.SSM_STATE, None)
        assert mgr._get_pool_roles(private) == (private_role, None)
        assert [mgr._get_layer_execution_group(layer) for layer in range(3)] == [
            required,
            required,
            attention,
        ]

        mgr.add_dummy_requests([123], token_nums=[8], is_gen=False)
        kv_cache = mgr.kv_cache_map[123]
        assert mgr.get_state_indices([123], [False]) == [
            kv_cache.get_ssm_block_base_index(required)
        ]
        assert mgr.get_request_state_slot(123, required) == (
            kv_cache.get_ssm_block_base_index(required)
        )
        assert mgr.get_request_state_slot(123, private) == (
            kv_cache.get_ssm_block_base_index(private)
        )
        assert mgr.get_request_state_slot(123, attention) is None
        assert mgr.get_request_state_slot(999999, required) is None
        assert kv_cache.get_ssm_block_base_index(private) >= 0
        # Verify group-id dispatch directly even when both pools allocate slot 0 for a single request.
        original_kv_cache = mgr.kv_cache_map[123]
        try:
            mgr.kv_cache_map[123] = _SlotCache({required: 11, private: 29})
            assert mgr.get_request_state_slot(123, required) == 11
            assert mgr.get_request_state_slot(123, private) == 29
            assert mgr.get_request_state_slot(123, attention) is None
        finally:
            mgr.kv_cache_map[123] = original_kv_cache
        private_view = mgr._get_state_buffer(0, private_role, torch.uint8, [256])
        num_private_pages = mgr.impl.get_page_index_upper_bound(LayerId(0), private_role)
        assert private_view.shape[0] == num_private_pages // mgr.impl.get_page_index_scale(
            LayerId(0), private_role
        )
        mgr._get_state_buffer(1, private_role, torch.uint8, [256])
        assert isinstance(mgr.check_invalid_values_in_kv_cache(), bool)

        page_table = build_page_table_from_manager(mgr)
        assert len(page_table.layer_groups) == len(mgr.impl.buffer_grouping)
        assert not page_table.layer_groups[private].pool_views
        assert not page_table.layer_groups[private].local_layers
        assert MambaPolicy._find_mamba_layer_group(page_table) is page_table.layer_groups[required]
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_hybrid_disagg_page_table_uses_qwen3_next_conv_sections():
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        conv_state_layout="q_k_v",
    )
    try:
        page_table = build_page_table_from_manager(mgr)
        mamba_group = page_table.layer_groups[0]

        assert isinstance(mamba_group, MambaLayerGroup)
        d_conv_m1 = mgr.conv_state_shape[1]
        conv_elem_size = mgr.all_conv_states[0].element_size()
        conv_view = next(pv for pv in mamba_group.pool_views if pv.pool_role == MAMBA_CONV_ROLE)
        assert conv_view.section_bytes == [
            dim * d_conv_m1 * conv_elem_size for dim in mgr.conv_section_dims
        ]
        assert mgr.conv_section_dims == [8, 8, 32]
    finally:
        mgr.shutdown()


_LayerCache = TypeVar("_LayerCache", bound=MambaLayerCache)


def _layer_cache_as(
    manager: MambaHybridCacheManagerV2, layer_idx: int, cache_type: type[_LayerCache]
) -> _LayerCache:
    cache = manager.mamba_layer_cache(layer_idx)
    assert isinstance(cache, cache_type)
    return cache


@skip_no_cuda
def test_v2_hybrid_intermediate_states_size_by_tokens_per_gen_step():
    spec_config = _make_wide_spec_config(max_draft_len=2, tokens_per_gen_step=5)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        spec_config=spec_config,
    )
    try:
        assert mgr.intermediate_ssm_states.shape[2] == 5
        assert mgr.intermediate_conv_states.shape[2] == 5
        layer_cache = _layer_cache_as(mgr, 0, Mamba2LayerCache)
        assert layer_cache.intermediate_ssm.data_ptr() == (
            mgr.intermediate_ssm_states[0].data_ptr()
        )
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize(
    "max_tokens,byte_limit,stochastic_rounding,expected_quota",
    [
        (512, 0, False, None),
        (None, 16 << 20, False, None),
        (512, 16 << 20, False, None),
        # Non-multiple of the 2 MiB native granularity forces initial rounding over budget.
        (None, 25 << 20, True, 24 << 20),
    ],
)
def test_v2_kda_replay_policy_allocates_logical_slot_caches(
    max_tokens, byte_limit, stochastic_rounding, expected_quota
):
    spec_config = MTPDecodingConfig(max_draft_len=2)
    policy = KDAReplayState(
        num_speculative_tokens=2,
        stochastic_rounding=stochastic_rounding,
    )
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        num_mamba_layers=2,
        spec_config=spec_config,
        conv_state_layout="q_k_v",
        mamba_d_conv=5,
        mamba_num_heads=6,
        mamba_n_groups=6,
        mamba_ssm_cache_dtype=torch.float32,
        speculative_state=policy,
        max_tokens=max_tokens,
        max_gpu_total_bytes=byte_limit,
    )
    try:
        assert isinstance(mgr, KimiK3HybridCacheManager)
        assert mgr._kda_replay is policy
        assert policy.intermediate_indices.shape == (4,)
        assert not hasattr(mgr, "get_replay_state_update_metadata")

        native_bytes = mgr.impl.get_quota(GPU_LEVEL)
        external_bytes = mgr._get_external_cache_bytes(mgr.impl)
        if stochastic_rounding:
            assert external_bytes > 0
        else:
            assert external_bytes == 0
        if byte_limit:
            assert native_bytes + external_bytes <= byte_limit
        if expected_quota is not None:
            assert native_bytes == expected_quota
        assert mgr.kv_cache_manager_py_config.cache_tiers[0].quota <= native_bytes

        layer_cache = _layer_cache_as(mgr, 0, KDAReplayLayerCache)
        assert not hasattr(layer_cache, "intermediate_ssm")
        assert not hasattr(layer_cache, "intermediate_conv_window")
        # The replay caches have replay slots of their own.
        cache_size = layer_cache.prev_num_accepted_tokens.shape[0]
        assert mgr.replay_layer_group_id is not None
        assert layer_cache.kda_conv_q.shape == (cache_size, 48, 6)
        assert layer_cache.kda_conv_k.shape == (cache_size, 48, 6)
        assert layer_cache.kda_conv_v.shape == (cache_size, 48, 6)
        assert layer_cache.kda_conv_q.dtype is torch.bfloat16
        assert layer_cache.kda_conv_q.stride(-2) == 1
        assert layer_cache.kda_k_cache.shape == (cache_size, 2, 48)
        assert layer_cache.kda_g_cache.shape == (cache_size, 2, 48)
        assert layer_cache.kda_v_cache.shape == (cache_size, 2, 48)
        # Six bf16 heads are 12 bytes, so the row is padded to 16 (stride 8)
        # to keep every nested per-draft view 16-byte aligned for CuTe.
        assert layer_cache.kda_beta_cache.shape == (cache_size, 2, 6)
        assert layer_cache.kda_beta_cache.stride(-2) == 8
        for layer_idx in range(2):
            for slot_idx in range(cache_size):
                for draft_idx in range(2):
                    assert (
                        _layer_cache_as(mgr, layer_idx, KDAReplayLayerCache)
                        .kda_beta_cache[slot_idx, draft_idx]
                        .data_ptr()
                        % _KDA_BETA_CACHE_ALIGNMENT_BYTES
                        == 0
                    )
        assert layer_cache.kda_k_cache.dtype is torch.bfloat16
        assert layer_cache.kda_g_cache.dtype is torch.float32
        assert layer_cache.kda_v_cache.dtype is torch.bfloat16
        assert layer_cache.kda_beta_cache.dtype is torch.bfloat16
        assert layer_cache.prev_num_accepted_tokens.data_ptr() == (
            policy.prev_num_accepted_tokens.data_ptr()
        )
        assert not hasattr(layer_cache, "intermediate_ssm")
        assert not hasattr(layer_cache, "intermediate_conv_window")
    finally:
        mgr.shutdown()


@pytest.mark.parametrize(
    ("spec_config", "conv_state_layout", "num_spec", "match"),
    [
        (None, "q_k_v", 2, "require speculative decoding"),
        (
            MTPDecodingConfig(max_draft_len=2),
            "q_k_v",
            1,
            "must match the draft length",
        ),
        (
            MTPDecodingConfig(max_draft_len=2),
            "x_b_c",
            2,
            "requires conv_state_layout='q_k_v'",
        ),
        (
            MTPDecodingConfig(max_draft_len=2),
            "q_k_v",
            2,
            "require equal",
        ),
    ],
)
def test_v2_kda_replay_policy_validates_configuration(
    spec_config,
    conv_state_layout,
    num_spec,
    match,
):
    policy = KDAReplayState(
        num_speculative_tokens=num_spec,
    )
    with pytest.raises(ValueError, match=match):
        _build_v2_hybrid_with_mamba_layer(
            spec_config=spec_config,
            conv_state_layout=conv_state_layout,
            speculative_state=policy,
        )


@skip_no_cuda
def test_v2_kda_replay_policy_supports_attention_only_pp_rank():
    policy = KDAReplayState(
        num_speculative_tokens=2,
    )
    mapping = Mapping(world_size=2, rank=1, tp_size=1, pp_size=2)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=1,
        mapping=mapping,
        spec_config=MTPDecodingConfig(max_draft_len=2),
        conv_state_layout="q_k_v",
        mamba_n_groups=4,
        speculative_state=policy,
    )
    try:
        assert isinstance(mgr, KimiK3HybridCacheManager)
        assert mgr.local_num_mamba_layers == 0
        assert mgr._kda_replay is policy
        assert policy.prev_num_accepted_tokens is None
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("kda_replay", [True, False], ids=["kda_replay", "no_replay"])
def test_v2_kda_replay_refuses_kv_pool_rebalance(kda_replay):
    """The KDA replay caches and prev_num_accepted_tokens hold one entry per SSM slot the pool keeps at construction,
    and a KV pool rebalance can grow that pool past them, so the manager refuses enable_kv_pool_rebalance with them;
    without them the rebalance stays allowed."""
    if not kda_replay:
        _build_v2_hybrid_with_mamba_layer(enable_kv_pool_rebalance=True).shutdown()
        return
    with pytest.raises(ValueError, match="enable_kv_pool_rebalance=False"):
        _build_v2_hybrid_with_mamba_layer(
            spec_config=MTPDecodingConfig(max_draft_len=2),
            conv_state_layout="q_k_v",
            mamba_n_groups=4,
            mamba_ssm_cache_dtype=torch.float32,
            kda_replay_num_spec=2,
            enable_kv_pool_rebalance=True,
        )


def _v2_kda_draft_record_manager(kda_draft_records, enable_block_reuse):
    """A V2 hybrid manager stub for _build_cache_config: one KDA layer with the replay caches and one attention
    layer."""
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.layer_specs = None
    mgr._generation_kv_capacity_headroom = 1
    mgr._has_cp_helix = False
    mgr.kv_cache_type = CacheTypeCpp.SELF
    mgr.head_dim_per_layer = [64, 64]
    mgr.pp_layers = [0, 1]
    mgr.mamba_pp_layers = [0]
    mgr._mamba_layer_mask = [True, False]
    # One 2 MiB grain per state slot, so the pool's slot count follows its grains (a Kimi K3 slot holds 27 MB).
    mgr.ssm_bytes = 2 << 20
    mgr.conv_bytes = 3 * 8 * 256 * 3 * torch.bfloat16.itemsize
    mgr.max_attention_window_vec = [128, 128]
    mgr.max_batch_size = 2
    mgr.mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    mgr.max_seq_len = 128
    mgr.max_num_tokens = 128
    mgr.tokens_per_block = 32
    mgr._ledger_tokens_per_block = mgr.tokens_per_block
    mgr.num_local_layers = 2
    mgr.local_num_mamba_layers = 1
    mgr._num_reserved_dummy_slots = 1
    mgr._min_reserved_dummy_slots = 0
    # No speculative config: one CUDA-graph padding dummy slot, as set above. The
    # quota error's max_batch_size search recomputes the slots from it.
    mgr.spec_config = None
    mgr.dtype = DataType.HALF
    mgr.enable_swa_scratch_reuse = False
    mgr.enable_stats = False
    mgr.num_extra_kv_tokens = 0
    mgr.get_layer_bytes_per_token = lambda **kwargs: 8
    # Layer 1's 256-byte pages of 32 tokens (_base_attention_layer_configs; layer 0 becomes the SSM layer).
    mgr._attention_cache_bytes_per_token = lambda: 8
    mgr._kda_replay = mgr._speculative_state = KDAReplayState(2, draft_records=kda_draft_records)
    # The drafts' records are, per draft, vn, beta * k and the decay, fp32 [H, K] each (24 KiB here).
    mgr.ssm_state_shape = [8, 256, 256]
    mgr.conv_section_dims = [8 * 256] * 3
    mgr.conv_state_shape = [3 * 8 * 256, 3]
    mgr._state_layout = SimpleNamespace(
        mamba_pp_layers=tuple(mgr.mamba_pp_layers),
        ssm_state_shape=tuple(mgr.ssm_state_shape),
        conv_state_shape=tuple(mgr.conv_state_shape),
        ssm_state_dtype=torch.float32,
        conv_state_dtype=torch.bfloat16,
        conv_section_dims=tuple(mgr.conv_section_dims),
    )
    mgr.kv_cache_config = KvCacheConfig(
        avg_seq_len=64,
        enable_block_reuse=enable_block_reuse,
        enable_partial_reuse=False,
    )
    # What __init__ declares: the replay buffers, a PRIVATE region with the slots KDA computes from the IndexMapper
    # slots (two leases per sequence with the overlap scheduler, plus the dummy slot), or buffers of the recurrent
    # layer configs with the drafts' records.
    mgr.layer_offsets = {0: 0, 1: 1}
    mgr.max_beam_width = 1
    mgr._index_mapper_capacity = 2 * mgr.max_batch_size + mgr._num_reserved_dummy_slots
    mgr._declare_regions()
    return mgr


def _ring_gate_manager(
    *,
    draft_len=3,
    head_dim=128,
    d_state=128,
    conv_dtype=torch.bfloat16,
    ssm_dtype=torch.bfloat16,
    conv_state_layout="q_k_v",
    mamba_pp_layers=(0,),
):
    return SimpleNamespace(
        spec_config=MTPDecodingConfig(max_draft_len=draft_len),
        _state_layout=SimpleNamespace(
            mamba_pp_layers=mamba_pp_layers,
            ssm_state_shape=(4, head_dim, d_state) if mamba_pp_layers else (),
            conv_state_dtype=conv_dtype,
            ssm_state_dtype=ssm_dtype,
            conv_state_layout=conv_state_layout,
        ),
    )


@pytest.mark.parametrize(
    ("env", "replay_enabled", "available", "overrides", "expected", "warns"),
    [
        ("1", True, True, {}, True, False),
        ("1", True, True, {"draft_len": 7}, True, False),
        (None, True, True, {}, False, False),
        ("1", False, True, {}, False, True),
        ("1", True, False, {}, False, True),
        ("1", True, True, {"ssm_dtype": torch.float32}, False, True),
        ("1", True, True, {"conv_dtype": torch.float16}, False, True),
        ("1", True, True, {"head_dim": 64}, False, True),
        ("1", True, True, {"draft_len": 2}, False, True),
        ("1", True, True, {"conv_state_layout": "x_b_c"}, False, True),
        ("force", True, True, {"mamba_pp_layers": ()}, False, False),
    ],
    ids=[
        "eligible_T4",
        "eligible_T8",
        "not_opted_in",
        "replay_off",
        "kernel_unavailable",
        "fp32_state",
        "fp16_model",
        "head_dim_64",
        "T3",
        "x_b_c_layout",
        "no_local_gdn_layers",
    ],
)
def test_gdn_flashinfer_ring_replay_gate(
    monkeypatch, env, replay_enabled, available, overrides, expected, warns
):
    if env is None:
        monkeypatch.delenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", env)
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.fla.flashinfer_cached_replay."
        "is_flashinfer_cached_replay_available",
        lambda: available,
    )
    warning_log = MagicMock()
    monkeypatch.setattr("tensorrt_llm._torch.modules.fla.cache_manager.logger.warning", warning_log)

    assert _use_flashinfer_ring_replay(_ring_gate_manager(**overrides), replay_enabled) is expected
    assert warning_log.called is warns


@pytest.mark.parametrize("available", [True, False], ids=["eligible", "kernel_unavailable"])
def test_gdn_flashinfer_ring_replay_gate_force(monkeypatch, available):
    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.fla.flashinfer_cached_replay."
        "is_flashinfer_cached_replay_available",
        lambda: available,
    )
    if available:
        assert _use_flashinfer_ring_replay(_ring_gate_manager(), True) is True
    else:
        with pytest.raises(RuntimeError, match="force"):
            _use_flashinfer_ring_replay(_ring_gate_manager(), True)


def test_gdn_flashinfer_ring_replay_gate_force_replay_disabled(monkeypatch):
    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.fla.flashinfer_cached_replay."
        "is_flashinfer_cached_replay_available",
        lambda: True,
    )
    with pytest.raises(RuntimeError, match="requires GDN replay"):
        _use_flashinfer_ring_replay(_ring_gate_manager(), False)


@skip_no_cuda
def test_v2_gdn_ring_replay_allocates_rings_instead_of_double_buffer():
    """Ring replay binds per-layer rings and the ring start, as views of the manager's recurrent-state pool, instead
    of the double-buffered history."""
    policy = GDNFlashInferRingReplayState(tokens_per_gen_step=4)
    mgr = _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=2,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        conv_state_layout="q_k_v",
        speculative_state=policy,
    )
    ring_size = FLASHINFER_REPLAY_RING_SIZE
    try:
        assert isinstance(mgr, Qwen35HybridCacheManager)
        assert mgr.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY
        assert not mgr.use_gdn_cached_replay_all_layer_commit
        assert (
            not hasattr(policy, "old_x")
            and not hasattr(policy, "old_B")
            and not hasattr(policy, "old_dt")
        )
        nheads, head_dim, d_state = mgr.ssm_state_shape
        layers, slots = mgr.local_num_mamba_layers, policy.cache_base.shape[0]
        assert slots == mgr.all_ssm_states[0].shape[0]
        n_groups = mgr._state_layout.n_groups_per_rank
        for layer in range(layers):
            assert policy.k_ring[layer].shape == (slots, n_groups, ring_size, d_state)
            assert policy.u_ring[layer].shape == (slots, nheads, ring_size, head_dim)
            assert policy.g_ring[layer].shape == (slots, nheads, ring_size)
            assert policy.g_ring[layer].dtype == torch.float32

        layer_cache = _layer_cache_as(mgr, 1, GDNLayerCache)
        offset = mgr.mamba_layer_offsets[1]
        assert layer_cache.old_x is None
        assert layer_cache.cache_base is policy.cache_base
        assert layer_cache.k_ring.data_ptr() == policy.k_ring[offset].data_ptr()
        assert layer_cache.u_ring.data_ptr() == policy.u_ring[offset].data_ptr()
        assert layer_cache.g_ring.data_ptr() == policy.g_ring[offset].data_ptr()
    finally:
        mgr.shutdown()
    assert policy.cache_base is None and policy.k_ring is None
    assert policy.u_ring is None and policy.g_ring is None


def test_v2_gdn_ring_replay_update_advances_ring_start():
    policy = GDNFlashInferRingReplayState(tokens_per_gen_step=4)
    policy.prev_num_accepted_tokens = torch.tensor([13, 13, 2, 13, 13], dtype=torch.int32)
    policy.cache_buf_idx = torch.zeros(5, dtype=torch.int32)
    policy.cache_base = torch.tensor([5, 20, 30, 7, 9], dtype=torch.int32)

    # Slot 0 holds a context request, slot 3 a dummy and slot 4 CUDA-graph padding.
    generation_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    policy.update(
        MambaAcceptanceBatch(
            attention_metadata=None,
            num_contexts=1,
            num_generations=4,
            num_accepted_tokens=torch.tensor([3, 2, 3, 3], dtype=torch.int32),
            accepted_positions=torch.tensor([2, 1, 2, 2], dtype=torch.int32),
            source_state_indices=generation_slots,
            destination_state_indices=generation_slots,
            is_dummy_request=torch.tensor([False, False, True, True]),
        )
    )

    # Slot 1 flushed (13 + 4 > 16): its start moves past the 13 folded rows and
    # wraps, (20 + 13) % 32 = 1. Slot 2 only appended. Others are untouched.
    assert policy.cache_base.tolist() == [5, 1, 30, 7, 9]
    assert policy.prev_num_accepted_tokens.tolist() == [13, 3, 4, 13, 13]


def test_v2_gdn_ring_replay_resets_context_slots():
    policy = GDNFlashInferRingReplayState(tokens_per_gen_step=4)
    policy.prev_num_accepted_tokens = torch.tensor([5, 6, 7], dtype=torch.int32)
    policy.cache_buf_idx = torch.ones(3, dtype=torch.int32)
    policy.cache_base = torch.tensor([5, 6, 7], dtype=torch.int32)
    ring_size = FLASHINFER_REPLAY_RING_SIZE
    policy.k_ring = torch.ones(2, 3, 1, ring_size, 4)
    policy.u_ring = torch.ones(2, 3, 2, ring_size, 4)
    policy.g_ring = torch.ones(2, 3, 2, ring_size)

    policy.reset_slots(torch.tensor([2]), [2])

    assert policy.prev_num_accepted_tokens.tolist() == [5, 6, 0]
    assert policy.cache_base.tolist() == [5, 6, 0]
    for ring in (policy.k_ring, policy.u_ring, policy.g_ring):
        assert not ring[:, 2].any()  # the new request's slot, in every layer
        assert ring[:, :2].all()  # other slots untouched


@pytest.mark.post_merge
def test_mamba_cache_manager_delegates_kda_replay_capability() -> None:
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode

    mgr = object.__new__(MambaCacheManager)
    mgr._impl = SimpleNamespace(kda_verify_mode=KDAVerifyMode.FUSED_REPLAY)

    assert mgr.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY


@skip_no_cuda
def test_v2_kda_replay_policy_records_acceptance_and_skips_dummy_rows():
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.local_num_mamba_layers = 1
    policy = KDAReplayState(
        num_speculative_tokens=2,
    )
    policy.prev_num_accepted_tokens = torch.tensor([7, 8, 9], dtype=torch.int32, device="cuda")
    policy.intermediate_indices = torch.arange(3, dtype=torch.int32, device="cuda")
    mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.tensor([False, False, True], device="cuda"), site=CopySite.RECURRENT_DUMMY_MASK
    )
    mgr._kda_replay = policy
    mgr._speculative_state = policy

    mgr._generation_state_indices = torch.arange(64, dtype=torch.int32, device="cuda")
    mgr.update_mamba_states(
        SimpleNamespace(num_seqs=3, num_contexts=1),
        torch.tensor([1, 3, 2], dtype=torch.int32, device="cuda"),
        state_indices=torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
    )

    assert policy.prev_num_accepted_tokens.tolist() == [7, 2, 9]


@pytest.mark.post_merge
def test_legacy_mamba_cache_manager_delegates_kda_replay_capability() -> None:
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode

    mgr = object.__new__(MambaCacheManager)
    mgr._impl = SimpleNamespace(kda_verify_mode=KDAVerifyMode.FUSED_REPLAY)

    assert mgr.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY

    t = torch.zeros(1)
    assert (
        PythonMambaCacheManager.State(conv=t, temporal=t).kda_verify_mode
        is KDAVerifyMode.INTERMEDIATE
    )


def test_v2_kda_replay_policy_resets_context_slots():
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    policy = KDAReplayState(
        num_speculative_tokens=2,
    )
    policy.prev_num_accepted_tokens = torch.tensor([5, 6, 7], dtype=torch.int32)
    mgr._kda_replay = policy
    mgr._speculative_state = policy
    mgr._state_indices_buffer = DeviceCopyBuffer(
        torch.tensor([2, 1], dtype=torch.int32), site=CopySite.RECURRENT_STATE_INDICES
    )
    mgr._host_state_indices = torch.tensor([2, 1], dtype=torch.int32)

    mgr._host_state_indices = mgr.cuda_state_indices.clone()
    mgr._reset_context_mamba_slots(num_contexts=1)

    assert policy.prev_num_accepted_tokens.tolist() == [5, 6, 0]


@skip_no_cuda
def test_v2_kda_replay_host_drafter_records_active_requests(monkeypatch):
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.local_num_mamba_layers = 1
    mgr.spec_config = SimpleNamespace(decoding_type="NGram")
    mgr._request_id_to_state_index = {101: 1, 303: 2, 505: 3}
    mgr._request_id_to_is_dummy = {101: False, 303: True, 505: False}
    policy = KDAReplayState(
        num_speculative_tokens=2,
    )
    policy.prev_num_accepted_tokens = torch.tensor([7, 8, 9, 10], dtype=torch.int32, device="cuda")
    mgr._kda_replay = policy
    mgr._speculative_state = policy
    policy.acceptance_pending = {101, 202, 404, 505}
    base_update = MagicMock()

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2.update_resources"
    )
    def update_resources(
        self: KVCacheManagerV2,
        scheduled_batch: ScheduledRequests,
        attn_metadata: "AttentionMetadata | None" = None,
        kv_cache_dtype_byte_size: float | None = None,
    ) -> None:
        base_update(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)

    monkeypatch.setattr(
        KVCacheManagerV2,
        "update_resources",
        update_resources,
    )
    all_accepted = SimpleNamespace(
        py_request_id=101,
        py_draft_tokens=[11, 12],
        py_num_accepted_draft_tokens=2,
    )
    completed = SimpleNamespace(
        py_request_id=202,
        py_draft_tokens=[21, 22],
        py_num_accepted_draft_tokens=1,
    )
    dummy = SimpleNamespace(
        py_request_id=303,
        py_draft_tokens=[31, 32],
        py_num_accepted_draft_tokens=1,
    )
    none_accepted = SimpleNamespace(
        py_request_id=505,
        py_draft_tokens=[51, 52],
        py_num_accepted_draft_tokens=0,
    )
    scheduled_batch = SimpleNamespace(
        generation_requests=[none_accepted, completed, dummy, all_accepted]
    )

    mgr.update_resources(scheduled_batch)

    base_update.assert_called_once_with(scheduled_batch, None, None)
    assert policy.prev_num_accepted_tokens.tolist() == [7, 2, 9, 0]
    # The batch's acceptances are recorded; another batch's are still pending.
    assert policy.acceptance_pending == {404}


_KDA_REPLAY_BUFFERS = (
    "kda_conv_q",
    "kda_conv_k",
    "kda_conv_v",
    "kda_k_cache",
    "kda_g_cache",
    "kda_v_cache",
    "kda_beta_cache",
)


class _SlotCache:
    """A V2 KV cache stand-in that reports per-group SSM slots and can be suspended."""

    def __init__(self, slot: int | dict[int, int]) -> None:
        self.slot = slot
        self.is_active = True

    def get_ssm_block_base_index(self, layer_group_id: int) -> int:
        if isinstance(self.slot, dict):
            return self.slot.get(int(layer_group_id), -1)
        return self.slot

    def suspend(self) -> None:
        self.is_active = False

    def close(self) -> None:
        self.is_active = False


def _v2_kda_replay_stub(num_slots=4, manager_cls=KimiK3HybridCacheManager, draft_records=False):
    """A V2 hybrid manager stub with CPU KDA replay buffers and one layer's V2 conv states ([Q | K | V] sections of 2
    channels, a committed window of 3), for the state-index setup that prepare_resources runs. Its replay slots are the
    state slots."""
    mgr = object.__new__(manager_cls)
    mgr.local_num_mamba_layers = 1
    mgr._kda_replay = KDAReplayState(2, draft_records=draft_records)
    mgr._speculative_state = mgr._kda_replay
    mgr.spec_config = SimpleNamespace(decoding_type="MTP")
    mgr._stream = None
    mgr._request_id_to_state_index = {}
    mgr._request_id_to_is_dummy = {}
    mgr._kda_replay.seed_on_resume = set()
    mgr._kda_replay.acceptance_pending = set()
    mgr._kda_replay.unseeded_requests = set()
    mgr._host_state_indices = torch.zeros(num_slots, dtype=torch.int32)
    mgr._state_indices_buffer = DeviceCopyBuffer(
        torch.zeros(num_slots, dtype=torch.int32), site=CopySite.RECURRENT_STATE_INDICES
    )
    mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.zeros(num_slots, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
    )
    mgr._dummy_request_mask_host = torch.zeros(num_slots, dtype=torch.bool)
    mgr.kv_cache_map = {}
    mgr.ssm_layer_group_id = 0
    mgr.impl = SimpleNamespace(buffer_grouping=[()])
    mgr._kda_replay.prev_num_accepted_tokens = torch.zeros(num_slots, dtype=torch.int32)
    for name in _KDA_REPLAY_BUFFERS:
        setattr(mgr._kda_replay, name, torch.zeros(1, num_slots, 2, 4))
    if draft_records:
        for name in _KDA_REPLAY_BUFFERS[3:]:
            setattr(mgr._kda_replay, name, None)
        mgr._kda_replay.kda_state_tok = torch.zeros(1, num_slots, 3, 2, 1, 2)
    mgr.conv_state_shape = [6, 3]
    mgr.conv_section_dims = [2, 2, 2]
    mgr.all_conv_states = [torch.zeros(num_slots, 6, 3)]
    mgr._kda_replay._conv_states = tuple(mgr.all_conv_states)
    mgr._kda_replay._committed_window = 3
    mgr._kda_replay._conv_section_dims = (2, 2, 2)
    mgr._kda_replay.on_cache_stream = lambda stream: contextlib.nullcontext()
    return mgr


def _write_kda_replay_slot(mgr, slot, accepted, value):
    """What a verify step leaves in its request's slot for the next one."""
    mgr._kda_replay.prev_num_accepted_tokens[slot] = accepted
    for buffer in mgr._kda_replay._layer_replay_buffers():
        buffer[:, slot] = value


def _kda_replay_slot(mgr, slot):
    return int(mgr._kda_replay.prev_num_accepted_tokens[slot]), [
        float(buffer[0, slot].flatten()[0]) for buffer in mgr._kda_replay._layer_replay_buffers()
    ]


@pytest.mark.parametrize(
    "manager_cls, draft_records",
    [
        (KimiK3HybridCacheManager, False),
        (KimiK3HybridCacheManager, True),
        (Glm5NextCacheManager, False),
        (Glm5NextCacheManager, True),
    ],
)
def test_v2_kda_replay_suspend_leaves_the_replay_state_to_the_request(manager_cls, draft_records):
    """A suspend does not forget the request's slots, and the resume seeds nothing: the replay state, pending drafts
    included, stays in the request's replay pages, which follow it."""
    mgr = _v2_kda_replay_stub(manager_cls=manager_cls, draft_records=draft_records)
    request = SimpleNamespace(py_request_id=1, is_dummy=False)
    mgr.kv_cache_map[1] = _SlotCache(0)
    mgr._setup_state_indices([request], num_contexts=0)
    _write_kda_replay_slot(mgr, 0, accepted=2, value=1.0)
    mgr.all_conv_states[0][0] = torch.arange(18.0).view(6, 3)

    mgr.suspend_request(request)
    assert mgr._request_id_to_state_index[1] == 0
    assert not mgr.kv_cache_map[1].is_active
    assert not mgr._kda_replay.seed_on_resume

    mgr.kv_cache_map[1].is_active = True
    mgr._setup_state_indices([request], num_contexts=0)
    assert _kda_replay_slot(mgr, 0) == (2, [1.0] * len(mgr._kda_replay._layer_replay_buffers()))


@pytest.mark.parametrize(
    "recorded_by", ["update_resources", "revert_allocate_generation", "keep_generation_allocation"]
)
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_v2_kda_replay_refuses_a_suspend_before_the_host_drafter_acceptance(
    monkeypatch, recorded_by, manager_cls
):
    """With a host drafter, update_resources records the acceptance of a batch's verify in the request's replay
    state, which must happen before the request's pages can move. A suspend between the batch's prepare_resources and
    its update_resources raises. Once update_resources has recorded it, or the batch is reverted or kept for a retry
    without running, the request suspends."""
    mgr = _v2_kda_replay_stub(manager_cls=manager_cls)
    if recorded_by == "update_resources":
        # update_resources records the acceptance with the CUDA kernel.
        if not torch.cuda.is_available():
            pytest.skip("the acceptance record needs CUDA")
        replay = mgr._kda_replay
        replay.prev_num_accepted_tokens = replay.prev_num_accepted_tokens.cuda()
    mgr.spec_config = SimpleNamespace(decoding_type="NGram")
    for method in ("prepare_resources", "update_resources"):
        monkeypatch.setattr(KVCacheManagerV2, method, MagicMock())
    # Stub the base skip paths down to undoing the step's per-request state.
    for method in ("revert_allocate_generation", "keep_generation_allocation"):
        monkeypatch.setattr(
            KVCacheManagerV2, method, lambda self, req: self._undo_generation_step(req)
        )
    request = SimpleNamespace(
        py_request_id=1, is_dummy=False, py_draft_tokens=[11, 12], py_num_accepted_draft_tokens=2
    )
    mgr.kv_cache_map[1] = _SlotCache(0)
    batch = SimpleNamespace(context_requests=[], generation_requests=[request])
    mgr.prepare_resources(batch)

    with pytest.raises(RuntimeError, match="acceptance"):
        mgr.suspend_request(request)
    assert mgr.kv_cache_map[1].is_active

    if recorded_by == "update_resources":
        mgr.update_resources(batch)
        assert int(mgr._kda_replay.prev_num_accepted_tokens[0]) == 2
    else:
        getattr(mgr, recorded_by)(request)
    mgr.suspend_request(request)
    assert not mgr.kv_cache_map[1].is_active


@pytest.mark.parametrize(
    "seeded, resume_slot",
    [(False, 0), (False, 2), (True, 2)],
    ids=["before_seeding_same_slot", "before_seeding", "after_seeding"],
)
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_v2_kda_replay_disagg_generation_request_suspends_its_transferred_state(
    monkeypatch, seeded, resume_slot, manager_cls
):
    """A disaggregated generation request whose transferred state has not seeded its replay caches yet is seeded when
    it resumes, in the slot it resumes in; a transfer completion while it is suspended seeds nothing. A seeded request
    keeps its replay state across the suspend, and the resume seeds nothing."""
    mgr = _v2_kda_replay_stub(manager_cls=manager_cls)

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2.prepare_resources"
    )
    def prepare_resources(self: KVCacheManagerV2, scheduled_batch: ScheduledRequests) -> None:
        pass

    monkeypatch.setattr(
        KVCacheManagerV2,
        "prepare_resources",
        prepare_resources,
    )
    request = SimpleNamespace(py_request_id=1, is_dummy=False, is_disagg_generation_init_state=True)
    mgr.kv_cache_map[1] = _SlotCache(0)
    _write_kda_replay_slot(mgr, 0, accepted=0, value=5.0)
    mgr.prepare_resources(SimpleNamespace(context_requests=[request], generation_requests=[]))
    request.is_disagg_generation_init_state = False
    window = torch.arange(18.0).view(6, 3)
    mgr.all_conv_states[0][0] = window
    if seeded:
        mgr.seed_kda_replay_caches_for_disagg_gen([1])
        _write_kda_replay_slot(mgr, 0, accepted=1, value=3.0)

    mgr.suspend_request(request)
    assert (1 in mgr._request_id_to_state_index) == seeded
    assert mgr.get_request_state_slot(1, mgr.ssm_layer_group_id) is None
    assert mgr._kda_replay.seed_on_resume == (set() if seeded else {1})
    assert not mgr.kv_cache_map[1].is_active
    if not seeded:
        # A transfer completion does not know the suspended request's slot and seeds nothing.
        mgr.seed_kda_replay_caches_for_disagg_gen([1])
        assert _kda_replay_slot(mgr, 0) == (0, [5.0] * len(mgr._kda_replay._layer_replay_buffers()))

    mgr.kv_cache_map[1].slot = resume_slot
    mgr.kv_cache_map[1].is_active = True
    # Before _setup_state_indices refreshes _request_id_to_state_index, the active
    # cache already holds the resumed slot.
    assert mgr.get_request_state_slot(1, mgr.ssm_layer_group_id) == resume_slot
    mgr.all_conv_states[0][resume_slot] = window
    mgr._setup_state_indices([request], num_contexts=0)
    assert mgr.get_state_indices([1]) == [resume_slot]
    if seeded:
        # Nothing is seeded again: the request's replay state moved with it (this stub keeps its replay buffers at
        # the state slots).
        assert _kda_replay_slot(mgr, resume_slot) == (
            1,
            [3.0] * len(mgr._kda_replay._layer_replay_buffers()),
        )
    else:
        for section, name in enumerate(("kda_conv_q", "kda_conv_k", "kda_conv_v")):
            assert torch.equal(
                getattr(mgr._kda_replay, name)[0, resume_slot][:, :3],
                window[2 * section : 2 * section + 2],
            )
        assert int(mgr._kda_replay.prev_num_accepted_tokens[resume_slot]) == 0
    assert not mgr._kda_replay.unseeded_requests
    assert not mgr._kda_replay.seed_on_resume

    mgr.suspend_request(request)


def _v2_kda_replay_manager_with_large_slots(
    manager_cls=KimiK3HybridCacheManager, num_spec=2, kv_cache_config=None, **kwargs
):
    """A real V2 hybrid manager at Kimi K3's per-rank KDA shapes (6 heads, K = V = 128, conv width 4) on 6 layers. An
    SSM slot (~2.25 MiB) is larger than the 2 MiB allocation grain, so the SSM pool holds a handful of slots, fewer
    than the replay region's fixed slot count, and runs out before the attention pages do. max_util_for_resume 1.0
    lets resume admit caches until the pool is full."""
    num_mamba_layers = 6
    mamba_mask = [True] * num_mamba_layers + [False]
    attn_mask = [False] * num_mamba_layers + [True]
    if manager_cls is Glm5NextCacheManager:
        kwargs.setdefault("index_state_dim", 16)
    if kv_cache_config is None:
        kv_cache_config = KvCacheConfig(
            max_tokens=4096, enable_block_reuse=False, max_util_for_resume=1.0
        )
    return manager_cls(
        mamba_params=MambaKVCacheParams(
            state_size=128,
            conv_kernel=4,
            num_heads=6,
            n_groups=6,
            head_dim=128,
            mamba_layer_mask=mamba_mask,
            target_full_attention_layer_mask=attn_mask,
            num_mamba_layers=num_mamba_layers,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        spec_config=MTPDecodingConfig(max_draft_len=num_spec),
        layer_mask=attn_mask,
        vocab_size=1024,
        conv_state_layout="q_k_v",
        kda_replay_num_spec=num_spec,
        **kwargs,
    )


def _take_ssm_slot(mgr, slot, others):
    """Create caches until the V2 runtime gives one of them ``slot``, moving the suspended owner's SSM page to the host
    tier; keep that one and close the rest. Each cache also takes a slot of the replay region, which has room for the
    IndexMapper's living caches, so the attempts stay within them."""
    holder = None
    attempts = mgr._state_layout.slot_capacity + 1
    if mgr.replay_layer_group_id is not None:
        attempts = min(attempts, mgr._index_mapper_capacity - len(mgr.kv_cache_map))
    for _ in range(attempts):
        cache = mgr.impl.create_kv_cache()
        assert cache.resume(mgr._stream.cuda_stream)
        others.append(cache)
        assert cache.resize(1)
        if cache.get_ssm_block_base_index(mgr.ssm_layer_group_id) == slot:
            holder = cache
            break
    assert holder is not None, "no cache took the suspended request's SSM slot"
    for cache in others:
        if cache is not holder:
            cache.close()
    others[:] = [holder]


def _fill_kda_slot(mgr, slot, replay_slot, generator):
    """Random V2 states at ``slot`` and replay state at ``replay_slot``: a new owner's prefill and verify rounds."""
    for layer_offset, (ssm_states, conv_states) in enumerate(
        zip(mgr.all_ssm_states, mgr.all_conv_states)
    ):
        ssm_states[slot] = torch.randn(ssm_states.shape[1:], generator=generator, device="cuda")
        conv_states[slot] = torch.randn(conv_states.shape[1:], generator=generator, device="cuda")
        for buffer in mgr._kda_replay.pool_layers[layer_offset].values():
            buffer[replay_slot] = torch.randn(buffer.shape[1:], generator=generator, device="cuda")
    mgr._kda_replay.prev_num_accepted_tokens[replay_slot] = 1


def _kda_request_rows(mgr, request_id):
    """Clones of a request's V2 states, replay buffers and accepted-draft count."""
    slot = mgr._request_id_to_state_index[request_id]
    (replay_slot,) = mgr.get_replay_state_indices([request_id])
    states = [buffer[slot].clone() for buffer in (*mgr.all_ssm_states, *mgr.all_conv_states)]
    replay = [
        buffer[replay_slot].clone()
        for layer in mgr._kda_replay.pool_layers
        for buffer in layer.values()
    ]
    return states, replay, int(mgr._kda_replay.prev_num_accepted_tokens[replay_slot])


def _kda_verify_round(mgr, request_id, layer_weights, round_idx, num_spec):
    """One verify of 1 + num_spec tokens on every KDA layer for the request, as the KDA mixer runs it: the states at
    its state slot, the conv and replay caches at its replay slot. The inputs depend only on the round. Returns the
    outputs."""
    tokens = 1 + num_spec
    slot = mgr._request_id_to_state_index[request_id]
    (replay_slot,) = mgr.get_replay_state_indices([request_id])
    pending = mgr._kda_replay.prev_num_accepted_tokens[replay_slot : replay_slot + 1].clone()
    slots = torch.tensor([slot], dtype=torch.int32, device="cuda")
    replay_slots = torch.tensor([replay_slot], dtype=torch.int32, device="cuda")
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    cu_seqlens[:1].sub_(pending)
    outputs = []
    for layer_offset, weights in enumerate(layer_weights):
        replay = mgr._kda_replay.pool_layers[layer_offset]
        generator = torch.Generator(device="cuda").manual_seed(1000 * round_idx + layer_offset)
        num_heads, head_dim = weights["A_log"].shape[0], 128

        def inputs(*shape):
            return torch.randn(shape, generator=generator, device="cuda").bfloat16()

        outputs.append(
            torch.ops.trtllm.kda_mtp_decode(
                x_q=inputs(1, tokens, num_heads, head_dim),
                x_k=inputs(1, tokens, num_heads, head_dim),
                x_v=inputs(1, tokens, num_heads, head_dim),
                w_q=weights["w_q"],
                w_k=weights["w_k"],
                w_v=weights["w_v"],
                cs_q=replay["kda_conv_q"],
                cs_k=replay["kda_conv_k"],
                cs_v=replay["kda_conv_v"],
                g=inputs(1, tokens, num_heads, head_dim),
                beta=inputs(1, tokens, num_heads),
                A_log=weights["A_log"],
                dt_bias=weights["dt_bias"],
                recurrent_state=mgr.all_ssm_states[layer_offset],
                k_cache=replay["kda_k_cache"],
                g_cache=replay["kda_g_cache"],
                v_cache=replay["kda_v_cache"],
                beta_cache=replay["kda_beta_cache"],
                ssm_state_indices=slots,
                cu_seqlens=cu_seqlens,
                num_spec=num_spec,
                num_accepted_tokens=pending,
                lower_bound=-5.0,
                scale=head_dim**-0.5,
                replay_state_indices=replay_slots,
            )
        )
    return torch.stack(outputs)


def _skip_without_k3_kda_verify() -> None:
    if not kc.sm100():
        pytest.skip("needs Kimi K3's KDA verify kernel on SM100 or SM103")
    pytest.importorskip("cutlass.cute")
    kc.load_ops()


def _k3_verify_round(mgr, request_id, layer_weights, round_idx, num_spec):
    """One verify of 1 + num_spec tokens on every KDA layer for the request, as Kimi K3's mixer runs it with the
    drafts' records: the state at its state slot; the conv windows, the records and the accepted-draft count at its
    replay slot. The projection rows depend only on the round. Returns the outputs."""
    slots = torch.tensor(
        [mgr._request_id_to_state_index[request_id]], dtype=torch.int32, device="cuda"
    )
    draft_slots = torch.tensor(
        mgr.get_replay_state_indices([request_id]), dtype=torch.int32, device="cuda"
    )
    outputs = []
    for layer_offset, weights in enumerate(layer_weights):
        cache = mgr.mamba_layer_cache(layer_offset)
        generator = torch.Generator(device="cuda").manual_seed(1000 * round_idx + layer_offset)
        proj = torch.randn(1 + num_spec, kc.PROJ, generator=generator, device="cuda")
        outputs.append(
            torch.ops.trtllm.k3_kda_verify(
                (0.5 * proj).bfloat16(),
                weights["w_fb"],
                weights["w_q"],
                weights["w_k"],
                weights["w_v"],
                weights["a_log"],
                weights["dt_bias"],
                weights["onorm_w"],
                cache.kda_conv_q,
                cache.kda_conv_k,
                cache.kda_conv_v,
                cache.temporal,
                cache.kda_state_tok,
                slots,
                draft_slots,
                cache.prev_num_accepted_tokens,
                num_spec,
                kc.LOWER_BOUND,
                kc.SCALE,
                kc.EPS,
            )
        )
    return torch.stack(outputs)


def _run_kda_verify_rounds(
    accepted_per_round, suspend_after=None, slot_taken=False, draft_records=False
):
    """Verify rounds of one request on a V2 manager at Kimi K3's per-rank KDA shapes, each accepting the given number
    of drafts. With ``suspend_after``, the request is suspended after that round's acceptance and resumed, its SSM slot
    taken and overwritten by another cache meanwhile when ``slot_taken``. With ``draft_records``, the manager keeps the
    drafts' records and Kimi K3's verify runs three drafts; otherwise the replay caches and ``kda_mtp_decode`` two.
    Returns every round's outputs and the request's final SSM states."""
    num_spec = 3 if draft_records else 2
    mgr = _v2_kda_replay_manager_with_large_slots(
        num_spec=num_spec, kda_draft_records=draft_records
    )
    others = []
    request = None
    try:
        assert mgr.replay_layer_group_id is not None
        (request,) = mgr.add_dummy_requests(
            [1], token_nums=[8], is_gen=True, max_num_draft_tokens=num_spec
        )
        generator = torch.Generator(device="cuda").manual_seed(7)
        num_heads, head_dim, width = 6, 128, 4
        if draft_records:
            layer_weights = [
                kc.make_weights(generator, include_projection=False) for _ in mgr.all_ssm_states
            ]
            verify_round = _k3_verify_round
        else:
            layer_weights = [
                {
                    "w_q": torch.randn(
                        num_heads * head_dim, width, generator=generator, device="cuda"
                    )
                    * 0.5,
                    "w_k": torch.randn(
                        num_heads * head_dim, width, generator=generator, device="cuda"
                    )
                    * 0.5,
                    "w_v": torch.randn(
                        num_heads * head_dim, width, generator=generator, device="cuda"
                    )
                    * 0.5,
                    "A_log": torch.randn(num_heads, generator=generator, device="cuda"),
                    "dt_bias": torch.randn(
                        num_heads * head_dim, generator=generator, device="cuda"
                    ),
                }
                for _ in mgr.all_ssm_states
            ]
            verify_round = _kda_verify_round
        # The state a prefill leaves: the V2 states, and the replay caches seeded from them with nothing pending.
        slot = mgr._request_id_to_state_index[1]
        for ssm_states, conv_states in zip(mgr.all_ssm_states, mgr.all_conv_states):
            ssm_states[slot] = 0.1 * torch.randn(
                ssm_states.shape[1:], generator=generator, device="cuda"
            )
            conv_states[slot] = torch.randn(
                conv_states.shape[1:], generator=generator, device="cuda"
            )
        mgr.seed_kda_replay_caches_for_disagg_gen([1])

        outputs = []
        for round_idx, accepted in enumerate(accepted_per_round):
            outputs.append(verify_round(mgr, 1, layer_weights, round_idx, num_spec))
            (replay_slot,) = mgr.get_replay_state_indices([1])
            mgr._kda_replay.prev_num_accepted_tokens[replay_slot] = accepted
            if round_idx == suspend_after:
                slot = mgr._request_id_to_state_index[1]
                before = _kda_request_rows(mgr, 1)
                mgr.suspend_request(request)
                if slot_taken:
                    _take_ssm_slot(mgr, slot, others)
                    holder_replay_slot = others[0].get_ssm_block_base_index(
                        mgr.replay_layer_group_id
                    )
                    _fill_kda_slot(mgr, slot, holder_replay_slot, generator)
                assert mgr.resume_request(request)
                mgr._setup_state_indices([request], num_contexts=0)
                if slot_taken:
                    assert mgr._request_id_to_state_index[1] != slot
                # The V2 states and the PRIVATE replay pages, pending drafts included, follow the request.
                after = _kda_request_rows(mgr, 1)
                assert after[2] == before[2] == accepted
                for actual, expected in zip((*after[0], *after[1]), (*before[0], *before[1])):
                    assert torch.equal(actual, expected)
        slot = mgr._request_id_to_state_index[1]
        states = torch.stack([ssm_states[slot] for ssm_states in mgr.all_ssm_states])
        torch.cuda.synchronize()
        return outputs, states
    finally:
        for cache in others:
            cache.close()
        if request is not None:
            mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("draft_records", [False, True], ids=["replay", "draft_records"])
@pytest.mark.parametrize("slot_taken", [True, False], ids=["slot_taken", "slot_kept"])
def test_v2_kda_replay_suspend_resume_matches_an_unsuspended_run(slot_taken, draft_records):
    """A request is suspended with two accepted drafts pending and resumes; every verify gives, bit for bit, the
    outputs and leaves the states of the same request never suspended. The pending drafts stay in the request's
    replay pages, which follow it, so the verify after the resume replays them itself.

    slot_taken: while the request is suspended, new caches fill the SSM pool, so the V2 runtime moves its SSM page to
    the host tier and gives its slot to one of them, which overwrites the slot's states and its own replay state; the
    request resumes in another SSM slot. slot_kept: nothing else runs while it is suspended.

    draft_records: Kimi K3's verify, whose drafts' records and conv windows are in the replay pages and whose state
    is in the recurrent region's page; replay: the replay caches of ``kda_mtp_decode``."""
    if draft_records:
        _skip_without_k3_kda_verify()
    else:
        from tensorrt_llm._torch.modules.kimi_kda._kda_kernels import is_kda_mtp_verify_available

        if not is_kda_mtp_verify_available():
            pytest.skip("needs the fused KDA verify kernel (sm_100 / sm_103 with the CuTe DSL)")
    accepted_per_round = [2, 1, 2, 0, 2, 1]
    suspend_after = 2
    expected_outputs, expected_states = _run_kda_verify_rounds(
        accepted_per_round, draft_records=draft_records
    )
    outputs, states = _run_kda_verify_rounds(
        accepted_per_round,
        suspend_after=suspend_after,
        slot_taken=slot_taken,
        draft_records=draft_records,
    )

    for round_idx, (actual, expected) in enumerate(zip(outputs, expected_outputs, strict=True)):
        assert torch.equal(actual, expected), f"verify round {round_idx}"
    assert torch.equal(states, expected_states)


@skip_no_cuda
@pytest.mark.parametrize(
    "manager_cls, kwargs",
    [
        (KimiK3HybridCacheManager, {}),
        (KimiK3HybridCacheManager, {"kda_draft_records": True}),
        (Glm5NextCacheManager, {}),
        (Glm5NextCacheManager, {"kda_draft_records": True}),
    ],
    ids=["kimi_k3", "kimi_k3_draft_records", "glm5_next", "glm5_next_draft_records"],
)
def test_v2_kda_replay_state_follows_a_suspended_request(monkeypatch, manager_cls, kwargs):
    """While a request is suspended, another cache takes its SSM slot and the runtime moves its SSM page to the host
    tier. On resume the states, replay buffers and accepted-draft count match their values before suspension
    for both shared and separate replay slots."""
    mgr = _v2_kda_replay_manager_with_large_slots(manager_cls, **kwargs)
    others = []
    request = None
    try:
        if manager_cls is Glm5NextCacheManager and kwargs.get("kda_draft_records", False):
            assert mgr.replay_layer_group_id is None
            replay_group = mgr.ssm_layer_group_id
        else:
            assert mgr.replay_layer_group_id not in (None, mgr.ssm_layer_group_id)
            replay_group = mgr.replay_layer_group_id
        assert (DataRole("kda_state_tok") in mgr._kda_replay_region.roles) == bool(kwargs)
        monkeypatch.setattr(
            mgr._kda_replay, "seed_transferred_slots", MagicMock(side_effect=AssertionError)
        )
        (request,) = mgr.add_dummy_requests(
            [1], token_nums=[8], is_gen=True, max_num_draft_tokens=2
        )
        generator = torch.Generator(device="cuda").manual_seed(3)
        slot = mgr._request_id_to_state_index[1]
        (replay_slot,) = mgr.get_replay_state_indices([1])
        _fill_kda_slot(mgr, slot, replay_slot, generator)
        mgr._kda_replay.prev_num_accepted_tokens[replay_slot] = 2
        before = _kda_request_rows(mgr, 1)

        mgr.suspend_request(request)
        _take_ssm_slot(mgr, slot, others)
        _fill_kda_slot(mgr, slot, others[0].get_ssm_block_base_index(replay_group), generator)
        assert mgr.resume_request(request)
        mgr._setup_state_indices([request], num_contexts=0)

        assert mgr._request_id_to_state_index[1] != slot
        after = _kda_request_rows(mgr, 1)
        assert after[2] == before[2] == 2
        for actual, expected in zip((*after[0], *after[1]), (*before[0], *before[1]), strict=True):
            assert torch.equal(actual, expected)
        torch.cuda.synchronize()
    finally:
        for cache in others:
            cache.close()
        if request is not None:
            mgr.free_resources(request)
        mgr.shutdown()


def _build_v2_mamba2_replay_manager(**kwargs):
    """A V2 Nemotron manager with Mamba2 replay on two layers."""
    kwargs.setdefault("num_mamba_layers", 2)
    return _build_v2_hybrid_with_mamba_layer(
        spec_config=MTPDecodingConfig(max_draft_len=2),
        use_replay_state_update=True,
        **kwargs,
    )


def _replay_history_rows(mgr, replay_slot):
    """Clones of one replay slot's PNAT, active buffer and per-layer history."""
    state = mgr._speculative_state
    history = [
        getattr(state, name)[layer][replay_slot].clone()
        for name in ("old_x", "old_B", "old_dt", "old_dA_cumsum")
        for layer in range(mgr.local_num_mamba_layers)
    ]
    return (
        int(state.prev_num_accepted_tokens[replay_slot]),
        int(state.cache_buf_idx[replay_slot]),
        history,
    )


def _fill_replay_slot(mgr, replay_slot, accepted, active_buffer, value):
    state = mgr._speculative_state
    state.prev_num_accepted_tokens[replay_slot] = accepted
    state.cache_buf_idx[replay_slot] = active_buffer
    for name in ("old_x", "old_B", "old_dt", "old_dA_cumsum"):
        for layer in range(mgr.local_num_mamba_layers):
            getattr(state, name)[layer][replay_slot].fill_(value)


def _assert_replay_slot_reset(mgr, replay_slot):
    accepted, active_buffer, history = _replay_history_rows(mgr, replay_slot)
    assert (accepted, active_buffer) == (0, 0)
    assert all(torch.count_nonzero(rows) == 0 for rows in history)


@skip_no_cuda
def test_v2_mamba2_replay_history_uses_private_kvcm_buffers():
    """Mamba2 replay history is the manager's replay-state region on the SSM layers: a PRIVATE layer group of its own
    and replay slots, a fixed pool of one slot per IndexMapper slot with the headroom resume needs, local to the worker
    in disaggregated serving, and not counted as recurrent cache."""
    mgr = _build_v2_mamba2_replay_manager(max_batch_size=2)
    try:
        replay_group = mgr.replay_layer_group_id
        assert replay_group is not None
        assert replay_group != mgr.ssm_layer_group_id
        assert isinstance(mgr._speculative_state, ReplayHistory)
        assert isinstance(mgr._replay_region, Mamba2ReplayRegion)
        assert mgr._replay_region.group_id == replay_group
        # One slot per living cache: 2 * max_batch_size with overlap + 1 CUDA-graph padding dummy.
        assert mgr._index_mapper_capacity == 2 * 2 + 1
        fixed_slots = math.ceil(
            mgr._index_mapper_capacity / mgr.kv_cache_config.max_util_for_resume
        )
        (region_config,) = mgr.kv_cache_manager_py_config.regions
        assert region_config.name == REPLAY_STATE_REGION
        assert region_config.fixed_slot_count == fixed_slots
        assert int(mgr.impl.get_region_group_id(REPLAY_STATE_REGION)) == replay_group
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        private_stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[replay_group]]
        assert private_stats.total == fixed_slots
        replay_slots = mgr._speculative_state.prev_num_accepted_tokens.shape[0]
        assert replay_slots == private_stats.total
        layer_cache = mgr.mamba_layer_cache(0)
        assert layer_cache.old_x.shape[0] == replay_slots
        # PNAT and the active buffer share one 16-byte row per slot.
        assert layer_cache.prev_num_accepted_tokens.stride(0) == 4
        assert layer_cache.cache_buf_idx.stride(0) == 4
        assert set(mgr._replay_region.layouts[0]) <= mgr.get_disagg_ignored_roles()
        page_table = build_page_table_from_manager(mgr)
        assert not page_table.layer_groups[replay_group].pool_views
        # The history is the replay-state region on the recurrent layers: never handed off, its own layer group, and
        # the source of the fixed replay quota. The recurrent state stays in the layers' configs, outside any region.
        layout = mgr.region_layout
        replay = layout.region(REPLAY_STATE_REGION)
        assert replay.life_cycle == RegionLifeCycle(AllocationUnit.REQUEST, HandOff.NEVER)
        assert replay.fixed_slot_count == fixed_slots
        assert [int(layer_id) for layer_id in layout.layer_ids(REPLAY_STATE_REGION)] == [
            mgr.layer_offsets[layer_id] for layer_id in mgr.mamba_pp_layers
        ]
        assert layout.owner(0, MambaRole.SSM_STATE) is None
        assert layout.owner(0, MambaRole.CONV_STATE) is None
        assert layout.roles(REPLAY_STATE_REGION, 0) == tuple(mgr._replay_region.layouts[0])
        assert mgr.get_region_group_ids(REPLAY_STATE_REGION) == (replay_group,)
        assert replay.bytes_per_slot() == _replay_layout_bytes(mgr._replay_region.layouts)
        assert mgr._fixed_region_quota() == fixed_slots * replay.bytes_per_slot()
        assert mgr._mamba_state_bytes_per_slot() == 2 * (mgr.ssm_bytes + mgr.conv_bytes)
        # The PRIVATE group is still listed as SSM storage, but not as recurrent cache.
        assert mgr._stats_life_cycle_metadata()[replay_group].kind == "ssm"

        mgr.add_dummy_requests([7], token_nums=[8], is_gen=False)
        kv_cache = mgr.kv_cache_map[7]
        assert mgr.get_state_indices([7], [False]) == [
            kv_cache.get_ssm_block_base_index(mgr.ssm_layer_group_id)
        ]
        assert mgr.get_replay_state_indices([7]) == [
            kv_cache.get_ssm_block_base_index(replay_group)
        ]
        assert mgr.cuda_replay_state_indices[0].item() == mgr.get_replay_state_indices([7])[0]
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_mamba2_replay_without_speculative_replay_declares_no_private_buffers(monkeypatch):
    """Managers without Mamba2 replay, and disaggregated context servers, keep replay slots equal to state slots and
    declare no replay region."""
    plain = _build_v2_hybrid_with_mamba_layer(num_mamba_layers=2)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    context_server = _build_v2_mamba2_replay_manager(is_disagg=True)
    try:
        for mgr in (plain, context_server):
            assert isinstance(mgr, NemotronHybridCacheManager)
            assert mgr.replay_layer_group_id is None
            assert not mgr.kv_cache_manager_py_config.regions
            assert mgr._fixed_region_quota() == 0
            assert mgr.cuda_replay_state_indices is mgr.cuda_state_indices
            mgr.add_dummy_requests([3], token_nums=[8], is_gen=False)
            assert mgr.get_replay_state_indices([3]) == mgr.get_state_indices([3], [False])
        # The context server's replay history is standalone and indexed by state slot.
        replay = context_server._speculative_state
        assert isinstance(replay, ReplayHistory)
        assert isinstance(replay.old_x, torch.Tensor)
        assert replay.old_x.shape[1] == context_server.all_ssm_states[0].shape[0]
    finally:
        plain.shutdown()
        context_server.shutdown()


class _ReplaySlotOverride:
    """A V2 KV cache whose base block in one group reads as another slot."""

    def __init__(self, kv_cache, group, slot):
        self._kv_cache, self._group, self._slot = kv_cache, group, slot

    def get_ssm_block_base_index(self, group):
        if group == self._group:
            return self._slot
        return self._kv_cache.get_ssm_block_base_index(group)

    def __getattr__(self, name):
        return getattr(self._kv_cache, name)


@skip_no_cuda
@pytest.mark.parametrize("family", ["mamba2", "gdn"])
def test_v2_steady_state_index_upload_tracks_private_replay_slots(family, monkeypatch):
    """A decode batch whose requests, SSM slots and dummy flags match the last upload keeps the manager's state-index
    upload, and the replay provider's own upload only while their PRIVATE replay slots match too: a replay page that
    moved without the SSM page is uploaded."""
    if family == "mamba2":
        mgr, max_draft_len = _build_v2_mamba2_replay_manager(), 2
    else:
        mgr, max_draft_len = _build_v2_gdn_replay_manager(), 3
    try:
        (request,) = mgr.add_dummy_requests(
            [1], token_nums=[8], is_gen=True, max_num_draft_tokens=max_draft_len
        )
        state_slot = mgr.get_state_indices([1], [False])[0]
        replay_slot = mgr.get_replay_state_indices([1])[0]
        buffer = mgr._replay_region._indices
        uploads = Mock(wraps=buffer.update)
        monkeypatch.setattr(buffer, "update", uploads)
        mgr._setup_state_indices([request])
        uploads.assert_not_called()

        num_replay_slots = mgr._speculative_state.prev_num_accepted_tokens.shape[0]
        moved = (replay_slot + 1) % num_replay_slots
        kv_cache = mgr.kv_cache_map[1]
        mgr.kv_cache_map[1] = _ReplaySlotOverride(kv_cache, mgr.replay_layer_group_id, moved)
        try:
            mgr._setup_state_indices([request])
        finally:
            mgr.kv_cache_map[1] = kv_cache
        assert mgr.get_state_indices([1], [False]) == [state_slot]
        assert mgr.get_replay_state_indices([1]) == [moved]
        uploads.assert_called_once()
        assert mgr._replay_region._host_indices[0].item() == moved
        assert mgr.cuda_replay_state_indices[0].item() == moved
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("manager_cls", [Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager])
def test_v2_replay_buffers_can_share_the_recurrent_state_slot(monkeypatch, manager_cls):
    """A GDN replay state whose kernels address its buffers by the recurrent-state slot has them declared by
    GDNReplayRegion as buffers of the recurrent layer's config: they join the recurrent-state group and slot, use the
    state index, count in every state slot, and take no fixed replay pool. The Triton history stands in for the
    FlashInfer rings, so this runs without FlashInfer."""
    monkeypatch.setattr(GDNReplayState, "replay_shares_state_slot", True)
    mgr = _build_v2_gdn_replay_manager(manager_cls)
    try:
        assert mgr._replay_region is not None and mgr._replay_region.region is None
        assert mgr.replay_layer_group_id is None
        assert not mgr.kv_cache_manager_py_config.regions
        assert mgr._fixed_region_quota() == 0
        first = mgr.mamba_pp_layers[0]
        layout = mgr._replay_region.layouts[first]
        assert REPLAY_STATE_REGION not in mgr.region_layout
        ssm_roles = {buffer.role for buffer in mgr.kv_cache_manager_py_config.layers[0].buffers}
        for role in layout:
            assert mgr.region_layout.owner(0, role) is None
            assert role in ssm_roles
            assert mgr.impl.get_buffer_group_id(LayerId(0), role) == mgr.ssm_layer_group_id
        # Each recurrent-state slot holds the replay buffers beside the recurrent state.
        assert mgr._mamba_state_bytes_per_slot() == mgr.local_num_mamba_layers * (
            mgr.ssm_bytes + mgr.conv_bytes
        ) + _replay_layout_bytes(mgr._replay_region.layouts)
        state = mgr._speculative_state
        assert state.prev_num_accepted_tokens.shape[0] == mgr.all_ssm_states[0].shape[0]
        assert set(layout) <= mgr.get_disagg_ignored_roles()
        assert mgr.cuda_replay_state_indices is mgr.cuda_state_indices

        for slot in range(state.prev_num_accepted_tokens.shape[0]):
            _fill_gdn_replay_slot(mgr, slot, accepted=13, active_buffer=1, value=float("nan"))
        mgr.add_dummy_requests([5], token_nums=[8], is_gen=True, max_num_draft_tokens=3)
        replay_slot = mgr.get_replay_state_indices([5])[0]
        assert replay_slot == mgr.get_state_indices([5], [False])[0]
        _assert_gdn_replay_slot_reset(mgr, replay_slot)
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_mamba2_private_replay_resets_fresh_pages_of_generation_dummies():
    """A PRIVATE page holds its previous owner's bytes. Requests that start in generation, such as CUDA-graph padding
    and attention-DP dummies, get their replay slot reset once; later steps keep their history, and the slot of a freed
    request is reset again for its next owner."""
    mgr = _build_v2_mamba2_replay_manager()
    try:
        state = mgr._speculative_state
        num_replay_slots = state.prev_num_accepted_tokens.shape[0]
        for slot in range(num_replay_slots):
            _fill_replay_slot(mgr, slot, accepted=13, active_buffer=1, value=float("nan"))

        requests = mgr.add_dummy_requests(
            [11, 12], token_nums=[8, 8], is_gen=True, max_num_draft_tokens=2
        )
        replay_slots = mgr.get_replay_state_indices([11, 12])
        assert len(set(replay_slots)) == 2
        for slot in replay_slots:
            _assert_replay_slot_reset(mgr, slot)
        untouched = [slot for slot in range(num_replay_slots) if slot not in replay_slots]
        assert all(int(state.prev_num_accepted_tokens[slot]) == 13 for slot in untouched)

        _fill_replay_slot(mgr, replay_slots[0], accepted=3, active_buffer=1, value=2.0)
        mgr._setup_state_indices(requests, num_contexts=0)
        assert _replay_history_rows(mgr, replay_slots[0])[:2] == (3, 1)

        mgr.free_resources(requests[0])
        (again,) = mgr.add_dummy_requests([11], token_nums=[8], is_gen=True, max_num_draft_tokens=2)
        _assert_replay_slot_reset(mgr, mgr.get_replay_state_indices([11])[0])
        assert _replay_history_rows(mgr, replay_slots[1])[:2] == (0, 0)
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("max_util_for_resume", [0.8, 1.0])
def test_v2_mamba2_replay_region_holds_every_living_cache(max_util_for_resume):
    """The manager sizes its replay-state region at one slot per IndexMapper slot, with the headroom resume needs below
    max_util_for_resume. Every living cache can suspend and resume while holding its replay slot."""
    mgr = _build_v2_mamba2_replay_manager(max_batch_size=2, max_util_for_resume=max_util_for_resume)
    try:
        assert mgr._index_mapper_capacity == 5
        expected = math.ceil(5 / max_util_for_resume)
        assert mgr.region_layout.region(REPLAY_STATE_REGION).fixed_slot_count == expected
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[mgr.replay_layer_group_id]]
        assert stats.total == expected
        request_ids = list(range(100, 105))
        for request_id in request_ids:
            mgr.add_dummy_requests([request_id], token_nums=[8], is_gen=False)
        assert len(mgr.kv_cache_map) == 5
        caches = [mgr.kv_cache_map[request_id] for request_id in request_ids]
        for cache in caches:
            cache.suspend()
        for cache in caches:
            assert cache.resume(mgr._stream.cuda_stream)
        stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[mgr.replay_layer_group_id]]
        assert stats.total - stats.free == 5
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize(
    "manager_cls",
    [NemotronHybridCacheManager, Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager],
)
def test_v2_replay_estimate_reserves_the_declared_fixed_pool(monkeypatch, manager_cls):
    """The cost estimate of the Mamba2 and GDN managers reserves exactly the bytes their replay provider's fixed pool
    takes, and the GPU quota adds those bytes as they are beside the ratio-sized pools, which alone are scaled by
    1 / max_util_for_resume."""
    max_util_for_resume = 0.8
    if manager_cls is NemotronHybridCacheManager:
        spec_config = MTPDecodingConfig(max_draft_len=2)
        mgr = _build_v2_mamba2_replay_manager(
            max_batch_size=2, max_util_for_resume=max_util_for_resume
        )
        provider_cls = Mamba2ReplayRegion
        family_module = "tensorrt_llm._torch.modules.mamba.cache_manager"
    else:
        spec_config = MTPDecodingConfig(max_draft_len=3)
        mgr = _build_v2_gdn_replay_manager(
            manager_cls, max_batch_size=2, max_util_for_resume=max_util_for_resume
        )
        provider_cls = GDNReplayRegion
        family_module = "tensorrt_llm._torch.modules.fla.cache_manager"
        monkeypatch.setattr(
            f"{family_module}._flashinfer_ring_replay_reason",
            lambda layout, spec_config, replay_enabled: (False, None),
        )
    try:
        provider = mgr._replay_region
        assert isinstance(provider, provider_cls)
        region = mgr.region_layout.region(REPLAY_STATE_REGION)
        fixed_bytes = region.fixed_slot_count * region.bytes_per_slot()
        assert fixed_bytes > 0
        assert region.bytes_per_slot() == provider.bytes_per_slot
        assert mgr._fixed_region_quota() == fixed_bytes
        assert (
            provider_cls.estimate_fixed_bytes(
                provider.bytes_per_slot,
                mgr.mapping,
                2,
                max_util_for_resume,
                spec_config=spec_config,
            )
            == fixed_bytes
        )
        # The manager's geometry: two recurrent layers of 4 heads, head_dim 8, d_state 8, one group, fp16 states.
        params = SimpleNamespace(
            num_heads=4,
            head_dim=8,
            state_size=8,
            n_groups=1,
            dtype=torch.float16,
            mamba_ssm_cache_dtype=torch.float16,
        )
        monkeypatch.setattr(
            f"{family_module}._get_local_mamba_cache_layout",
            lambda *args, **kwargs: (params, mgr.local_num_mamba_layers, 1),
        )
        estimate = manager_cls._estimate_fixed_region_bytes(
            None,
            mgr.mapping,
            max_batch_size=2,
            kv_cache_config=mgr.kv_cache_config,
            spec_config=spec_config,
        )
        assert estimate == fixed_bytes
        ratio_sized_quota = mgr._get_quota_from_max_tokens(mgr.kv_cache_config.max_tokens)
        assert mgr.kv_cache_manager_py_config.cache_tiers[0].quota == (
            math.ceil(ratio_sized_quota / max_util_for_resume) + fixed_bytes
        )
        # A disaggregated context server keeps no replay history.
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        assert (
            manager_cls._estimate_fixed_region_bytes(
                None,
                mgr.mapping,
                max_batch_size=2,
                kv_cache_config=mgr.kv_cache_config,
                spec_config=spec_config,
                is_disagg=True,
            )
            == 0
        )
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_mamba2_replay_history_is_not_committed_for_reuse():
    """A finished request commits its recurrent snapshot for prefix reuse but not its replay history. The PRIVATE pool
    is empty once the request is freed, a request reusing the prefix matches only the recurrent snapshot, and its
    replay bookkeeping starts from reset values."""
    mgr = _build_v2_mamba2_replay_manager(
        enable_block_reuse=True,
        additional_snapshot_offsets_from_end=[0],
    )
    source = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=list(range(64)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    reader = LlmRequest(
        request_id=2,
        max_new_tokens=1,
        input_tokens=list(range(65)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    try:
        replay_group = mgr.replay_layer_group_id
        _run_v2_hybrid_context(mgr, source, state_value=1)
        source_slot = mgr.get_replay_state_indices([1])[0]
        _fill_replay_slot(mgr, source_slot, accepted=5, active_buffer=1, value=7.0)
        mgr.free_resources(source)

        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        private_stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[replay_group]]
        assert private_stats.free == private_stats.total

        mgr.prepare_expect_snapshot_points([reader])
        assert mgr.prepare_context(reader)
        reader_cache = mgr.kv_cache_map[2]
        assert reader_cache.reuse_status[mgr.ssm_layer_group_id].complete
        assert not reader_cache.reuse_status[replay_group].complete
        batch = ScheduledRequests()
        batch.append_context_request(reader)
        mgr.prepare_resources(batch)
        assert reader.prepopulated_prompt_len == 64
        state_index = mgr.get_state_indices([2], [False])[0]
        for buffer in (*mgr.all_ssm_states, *mgr.all_conv_states):
            assert torch.all(buffer[state_index] == 1)
        _assert_replay_slot_reset(mgr, mgr.get_replay_state_indices([2])[0])
    finally:
        for request in (source, reader):
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


def _v2_mamba2_replay_manager_with_large_slots():
    """A real V2 Nemotron manager with Mamba2 replay at a TP-split Nemotron-H layer shape (16 heads, head_dim 64,
    d_state 128, one group) on 6 layers with fp32 states. An SSM slot (~3 MiB) is larger than the 2 MiB allocation
    grain, so the SSM pool holds a handful of slots, fewer than the replay region's fixed slot count, and runs out
    before the attention pages do. max_util_for_resume 1.0 lets resume admit caches until the pool is full."""
    num_mamba_layers = 6
    mamba_mask = [True] * num_mamba_layers + [False]
    attn_mask = [False] * num_mamba_layers + [True]
    return NemotronHybridCacheManager(
        mamba_params=MambaKVCacheParams(
            state_size=128,
            conv_kernel=4,
            num_heads=16,
            n_groups=1,
            head_dim=64,
            mamba_layer_mask=mamba_mask,
            target_full_attention_layer_mask=attn_mask,
            num_mamba_layers=num_mamba_layers,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=KvCacheConfig(
            max_tokens=4096, enable_block_reuse=False, max_util_for_resume=1.0
        ),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        spec_config=MTPDecodingConfig(max_draft_len=2),
        layer_mask=attn_mask,
        vocab_size=1024,
        use_replay_state_update=True,
    )


def _mamba2_verify_round(mgr, request_id, layer_weights, round_idx):
    """One verify of the request's three tokens on every Mamba2 layer, as the mixer runs the replay kernel; the inputs
    depend only on the round. Returns the outputs."""
    from einops import repeat

    from tensorrt_llm._torch.modules.mamba.replay_metadata import (
        REPLAY_WORK_ITEM_WIDTH,
        _build_replay_work_items_torch,
    )
    from tensorrt_llm._torch.modules.mamba.replay_selective_state_update import (
        replay_selective_state_update,
    )

    state_slots = torch.tensor(
        mgr.get_state_indices([request_id], [False]), dtype=torch.int32, device="cuda"
    )
    replay_slots = torch.tensor(
        mgr.get_replay_state_indices([request_id]), dtype=torch.int32, device="cuda"
    )
    metadata = mgr.get_replay_state_update_metadata()
    tokens = metadata.replay_step_width
    work_items = torch.zeros(1, REPLAY_WORK_ITEM_WIDTH, dtype=torch.int32, device="cuda")
    n_writes = torch.zeros(1, dtype=torch.int32, device="cuda")
    _build_replay_work_items_torch(
        state_slots,
        metadata.prev_num_accepted_tokens,
        metadata.cache_buf_idx,
        work_items,
        n_writes,
        metadata.replay_step_width,
        metadata.replay_history_size,
        replay_slots,
    )
    num_heads, head_dim, d_state = mgr.ssm_state_shape
    outputs = []
    for layer_offset, weights in enumerate(layer_weights):
        layer_cache = mgr.mamba_layer_cache(mgr.mamba_pp_layers[layer_offset])
        generator = torch.Generator(device="cuda").manual_seed(1000 * round_idx + layer_offset)

        def inputs(*shape):
            return torch.randn(shape, generator=generator, device="cuda").bfloat16()

        out = torch.empty(1, tokens, num_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        replay_selective_state_update(
            layer_cache.temporal,
            layer_cache.old_x,
            layer_cache.old_B,
            layer_cache.old_dt,
            layer_cache.old_dA_cumsum,
            layer_cache.cache_buf_idx,
            layer_cache.prev_num_accepted_tokens,
            inputs(1, tokens, num_heads, head_dim),
            repeat(inputs(1, tokens, num_heads), "b t h -> b t h p", p=head_dim),
            weights["A"],
            inputs(1, tokens, 1, d_state),
            inputs(1, tokens, 1, d_state),
            D=weights["D"],
            dt_bias=weights["dt_bias"],
            dt_softplus=True,
            state_batch_indices=state_slots,
            replay_batch_indices=replay_slots,
            out=out,
            n_writes=n_writes,
            replay_work_items=work_items,
        )
        outputs.append(out)
    return torch.stack(outputs)


def _run_mamba2_verify_rounds(accepted_per_round, suspend_after=None, slot_taken=False):
    """Verify rounds of one request on a V2 manager with Mamba2 replay, each accepting the given number of tokens. With
    ``suspend_after``, the request is suspended after that round's acceptance and resumed, its SSM slot taken and
    overwritten by another cache meanwhile when ``slot_taken``. Returns every round's outputs and the request's final
    SSM states."""
    from einops import repeat

    mgr = _v2_mamba2_replay_manager_with_large_slots()
    others = []
    request = None
    try:
        (request,) = mgr.add_dummy_requests(
            [1], token_nums=[8], is_gen=True, max_num_draft_tokens=2
        )
        generator = torch.Generator(device="cuda").manual_seed(7)
        num_heads, head_dim, d_state = mgr.ssm_state_shape
        layer_weights = []
        for _ in mgr.all_ssm_states:
            A = -torch.rand(num_heads, generator=generator, device="cuda") - 0.5
            layer_weights.append(
                {
                    "A": repeat(A, "h -> h p n", p=head_dim, n=d_state),
                    "D": repeat(
                        torch.randn(num_heads, generator=generator, device="cuda").bfloat16(),
                        "h -> h p",
                        p=head_dim,
                    ),
                    "dt_bias": repeat(
                        torch.randn(num_heads, generator=generator, device="cuda").bfloat16(),
                        "h -> h p",
                        p=head_dim,
                    ),
                }
            )
        # The state a prefill leaves; the replay history starts empty.
        slot = mgr.get_state_indices([1], [False])[0]
        for ssm_states in mgr.all_ssm_states:
            ssm_states[slot] = 0.1 * torch.randn(
                ssm_states.shape[1:], generator=generator, device="cuda"
            )
        _assert_replay_slot_reset(mgr, mgr.get_replay_state_indices([1])[0])

        metadata = mgr.get_replay_state_update_metadata()
        outputs = []
        for round_idx, accepted in enumerate(accepted_per_round):
            outputs.append(_mamba2_verify_round(mgr, 1, layer_weights, round_idx))
            replay_slot = mgr.get_replay_state_indices([1])[0]
            _advance_replay_state(
                metadata,
                torch.tensor([replay_slot], dtype=torch.int32, device="cuda"),
                torch.tensor([accepted], dtype=torch.int32, device="cuda"),
            )
            if round_idx == suspend_after:
                slot = mgr.get_state_indices([1], [False])[0]
                history = _replay_history_rows(mgr, replay_slot)
                mgr.suspend_request(request)
                if slot_taken:
                    _take_ssm_slot(mgr, slot, others)
                    holder = others[0]
                    holder_replay_slot = holder.get_ssm_block_base_index(mgr.replay_layer_group_id)
                    for ssm_states in mgr.all_ssm_states:
                        ssm_states[slot] = torch.randn(
                            ssm_states.shape[1:], generator=generator, device="cuda"
                        )
                    _fill_replay_slot(
                        mgr, holder_replay_slot, accepted=9, active_buffer=1, value=3.0
                    )
                assert mgr.resume_request(request)
                mgr._setup_state_indices([request], num_contexts=0)
                if slot_taken:
                    assert mgr.get_state_indices([1], [False])[0] != slot
                # The PRIVATE pages, and with them PNAT, the active buffer and the history, follow the request.
                resumed = _replay_history_rows(mgr, mgr.get_replay_state_indices([1])[0])
                assert resumed[:2] == history[:2]
                assert all(torch.equal(a, b) for a, b in zip(resumed[2], history[2], strict=True))
        slot = mgr.get_state_indices([1], [False])[0]
        states = torch.stack([ssm_states[slot] for ssm_states in mgr.all_ssm_states])
        torch.cuda.synchronize()
        return outputs, states
    finally:
        for cache in others:
            cache.close()
        if request is not None:
            mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("slot_taken", [True, False], ids=["slot_taken", "slot_kept"])
def test_v2_mamba2_replay_suspend_resume_matches_an_unsuspended_run(slot_taken):
    """A request is suspended with accepted tokens in its replay history and resumes; every verify gives, bit for bit,
    the outputs and leaves the states of the same request never suspended.

    slot_taken: while the request is suspended, new caches fill the SSM pool, so the V2 runtime moves its SSM page to
    the host tier and gives its slot to one of them, which overwrites the slot's state and its own replay history; the
    request resumes in another SSM slot. slot_kept: nothing else runs while it is suspended."""
    if get_sm_version() < 90:
        pytest.skip("the replay kernel's main path needs sm_90+")
    accepted_per_round = [2, 1, 3, 3, 2, 1, 3, 2]
    suspend_after = 3
    expected_outputs, expected_states = _run_mamba2_verify_rounds(accepted_per_round)
    outputs, states = _run_mamba2_verify_rounds(
        accepted_per_round, suspend_after=suspend_after, slot_taken=slot_taken
    )
    for round_idx, (actual, expected) in enumerate(zip(outputs, expected_outputs, strict=True)):
        assert torch.equal(actual, expected), f"verify round {round_idx}"
    assert torch.equal(states, expected_states)


@skip_no_cuda
@pytest.mark.parametrize("mode", [RestoreMode.CPU, RestoreMode.NONE])
def test_v2_kda_replay_sleep_restores_slot_history(mode):
    tag = "kda_replay_sleep"
    with virtual_memory.maybe_scope(True, tag, RestoreMode.CPU) as pool:
        mgr = _build_v2_hybrid_with_mamba_layer(
            spec_config=MTPDecodingConfig(max_draft_len=2),
            conv_state_layout="q_k_v",
            mamba_n_groups=4,
            mamba_ssm_cache_dtype=torch.float32,
            kda_replay_num_spec=2,
            host_cache_size=16 << 20,
        )
    try:
        assert isinstance(mgr, KimiK3HybridCacheManager)
        assert pool is not None
        replay = mgr._kda_replay
        assert replay is not None and replay.prev_num_accepted_tokens is not None
        hole = mgr.add_dummy_requests([100], token_nums=[8], is_gen=True)[0]
        requests = mgr.add_dummy_requests([101, 102], token_nums=[8, 8], is_gen=True)
        mgr.free_resources(hole)
        old_slots = mgr.get_replay_state_indices([101, 102])
        replay.prev_num_accepted_tokens[old_slots] = torch.tensor(
            [1, 2], dtype=torch.int32, device="cuda"
        )
        assert replay.pool_layers is not None
        replay_buffers = tuple(
            layer[name] for layer in replay.pool_layers for name in _KDA_REPLAY_BUFFERS
        )
        for offset, replay_buffer in enumerate(replay_buffers):
            replay_buffer[old_slots[0]].fill_(offset * 10 + 1)
            replay_buffer[old_slots[1]].fill_(offset * 10 + 2)
        expected_rows = [replay_buffer[old_slots].clone() for replay_buffer in replay_buffers]
        expected_counts = replay.prev_num_accepted_tokens[old_slots].clone()
        if mode == RestoreMode.NONE:
            expected_counts.zero_()
            for expected in expected_rows:
                expected.zero_()

        mgr.release_memory(mode)
        assert virtual_memory.release_with_tag(tag) > 0
        assert virtual_memory.materialize_with_tag(tag) > 0
        torch.cuda.synchronize()
        mgr.materialize_memory()
        mgr._setup_state_indices(requests)

        new_slots = mgr.get_replay_state_indices([101, 102])
        replay_group = mgr.replay_layer_group_id
        if replay_group is None:
            replay_group = mgr.ssm_layer_group_id
        assert new_slots == [
            mgr.kv_cache_map[rid].get_ssm_block_base_index(replay_group) for rid in (101, 102)
        ]
        torch.testing.assert_close(replay.prev_num_accepted_tokens[new_slots], expected_counts)
        for replay_buffer, expected in zip(replay_buffers, expected_rows):
            torch.testing.assert_close(replay_buffer[new_slots], expected)
    finally:
        mgr.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("recover_release", [False, True])
@pytest.mark.parametrize("mode", [RestoreMode.CPU, RestoreMode.MEMSET])
@pytest.mark.parametrize("local_num_mamba_layers", [0, 1])
@pytest.mark.parametrize("new_slot", [5, 7])
@pytest.mark.parametrize("replay_slot", [None, 11])
@pytest.mark.parametrize(
    "manager_cls,region_cls,region_name",
    [
        (MambaHybridCacheManagerV2, None, None),
        (NemotronHybridCacheManager, Mamba2ReplayRegion, "_replay_region"),
        (Qwen35HybridCacheManager, GDNReplayRegion, "_replay_region"),
        (Qwen4ExpHybridCacheManager, GDNReplayRegion, "_replay_region"),
        (KimiK3HybridCacheManager, KDAReplayRegion, "_kda_replay_region"),
        (Glm5NextCacheManager, KDAReplayRegion, "_kda_replay_region"),
    ],
)
def test_v2_sleep_restore_refreshes_active_slots(
    monkeypatch: pytest.MonkeyPatch,
    local_num_mamba_layers: int,
    new_slot: int,
    mode: RestoreMode,
    recover_release: bool,
    replay_slot: int | None,
    manager_cls,
    region_cls,
    region_name,
) -> None:
    """Both wakeup and recovered release must refresh Python-owned SSM slots."""
    mgr = object.__new__(manager_cls)
    mgr._sleep_restore_mode = None if recover_release else mode
    mgr.event_manager = None
    mgr.conversation_manager = None
    mgr._fresh_pages_filled = set()
    mgr.impl = MagicMock(
        init_config=SimpleNamespace(
            cache_tiers=[GpuCacheTierConfig(quota=16 << 20), HostCacheTierConfig(quota=16 << 20)]
        )
    )
    mgr.impl.is_memory_ready.return_value = True
    mgr.impl.is_stats_excluded.return_value = True
    mgr.local_num_mamba_layers = local_num_mamba_layers
    mgr.ssm_layer_group_id = 0
    mgr._request_id_to_state_index = {101: 5, 202: 9}
    region = None
    if region_cls is not None:
        if region_cls is KDAReplayRegion:
            mgr._kda_replay = state = KDAReplayState(2)
        else:
            state = MagicMock()
        region = region_cls(state, SimpleNamespace(mamba_pp_layers=[]), {}, 4, 1.0)
        region.group_id = None if replay_slot is None else 1
        region._request_indices = {101: 6, 202: 10}
        region._initialized_requests = {101, 202}
        region._last_index_key = ((101,), (6,))
        setattr(mgr, region_name, region)
    mgr._steady_state_index_key = "previous upload"
    mgr.kv_cache_map = {
        101: SimpleNamespace(
            is_active=True,
            batch_row=None,
            num_committed_tokens=0,
            get_ssm_block_base_index=MagicMock(
                side_effect=lambda group: new_slot if group == 0 else replay_slot
            ),
        ),
        202: SimpleNamespace(is_active=False, num_committed_tokens=0),
        303: SimpleNamespace(is_active=True, batch_row=None, num_committed_tokens=0),
    }
    mgr._stream = MagicMock()
    mgr._restore_page_index_bufs = MagicMock()
    mgr._on_state_slots_relocated = MagicMock()
    stream_scope = MagicMock(return_value=contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", stream_scope)

    if recover_release:
        mgr.impl.release_gpu_memory.side_effect = ResourceBusyError("release recovered")
        with pytest.raises(MemoryReleaseAbortedError):
            mgr.release_memory(mode)
        mgr.impl.release_gpu_memory.assert_called_once_with(discard=mode == RestoreMode.MEMSET)
        mgr.impl.materialize_gpu_memory.assert_not_called()
    else:
        mgr.materialize_memory()
        mgr.impl.materialize_gpu_memory.assert_called_once_with(zero=True)

    assert mgr._sleep_restore_mode is None
    assert mgr._restore_page_index_bufs.call_count == 2
    if local_num_mamba_layers and new_slot != 5:
        mgr._on_state_slots_relocated.assert_called_once_with([5], [new_slot])
        stream_scope.assert_called_once_with(mgr._stream)
        assert mgr._stream.synchronize.call_count == 2
        assert mgr._request_id_to_state_index == {101: new_slot, 202: 9}
    else:
        mgr._on_state_slots_relocated.assert_not_called()
        stream_scope.assert_not_called()
        mgr._stream.synchronize.assert_called_once_with()
        assert mgr._request_id_to_state_index == {101: 5, 202: 9}
    if region is not None:
        expected_replay = replay_slot if local_num_mamba_layers and replay_slot is not None else 6
        assert region.request_indices([101, 202]) == [expected_replay, 10]
        if manager_cls in (KimiK3HybridCacheManager, Glm5NextCacheManager):
            expected_slot = (
                mgr._request_id_to_state_index[101] if replay_slot is None else expected_replay
            )
            assert mgr.get_replay_state_indices([101]) == [expected_slot]
        assert region._initialized_requests == {101, 202}
        assert region._last_index_key == (None if local_num_mamba_layers else ((101,), (6,)))
    assert mgr._steady_state_index_key == (None if local_num_mamba_layers else "previous upload")


@pytest.mark.cpu_only
@pytest.mark.parametrize("region_cls", [Mamba2ReplayRegion, GDNReplayRegion, KDAReplayRegion])
@pytest.mark.parametrize("group_id", [None, 1])
def test_replay_restore_without_surviving_requests(region_cls, group_id):
    region = region_cls(MagicMock(), SimpleNamespace(mamba_pp_layers=[]), {}, 4, 1.0)
    region.group_id = group_id
    region._last_index_key = ((101,), (6,))
    region.restore_indices({})
    assert region._last_index_key is None
    assert region._request_indices == {}
    assert region._initialized_requests == set()


def test_v2_kda_replay_policy_seeds_disaggregated_generation_slots():
    policy = KDAReplayState(
        num_speculative_tokens=2,
    )
    policy._conv_section_dims = (2, 2, 2)
    policy.prev_num_accepted_tokens = torch.full((4,), 5, dtype=torch.int32)

    def dim_contiguous_conv_cache() -> torch.Tensor:
        return torch.full((2, 4, 6, 2), 7.0).transpose(-1, -2)

    policy.kda_conv_q = dim_contiguous_conv_cache()
    policy.kda_conv_k = dim_contiguous_conv_cache()
    policy.kda_conv_v = dim_contiguous_conv_cache()
    policy.kda_k_cache = torch.full((2, 4, 2, 2), 7.0, dtype=torch.bfloat16)
    policy.kda_g_cache = torch.full((2, 4, 2, 2), 7.0)
    policy.kda_v_cache = torch.full((2, 4, 2, 2), 7.0, dtype=torch.bfloat16)
    policy.kda_beta_cache = torch.full((2, 4, 2, 1), 7.0, dtype=torch.bfloat16)
    manager = SimpleNamespace(
        conv_state_shape=[6, 4],
        _request_id_to_state_index={101: 1, 202: 3},
        all_conv_states=[
            torch.arange(4 * 6 * 4, dtype=torch.float32).reshape(4, 6, 4),
            torch.arange(4 * 6 * 4, dtype=torch.float32).reshape(4, 6, 4) + 1000,
        ],
    )

    policy._conv_states = tuple(manager.all_conv_states)
    policy._committed_window = manager.conv_state_shape[1]
    policy.seed_transferred_slots(torch.tensor([1, 3]))

    for layer_offset, conv_state in enumerate(manager.all_conv_states):
        for slot in (1, 3):
            for replay_buffer, start in (
                (policy.kda_conv_q, 0),
                (policy.kda_conv_k, 2),
                (policy.kda_conv_v, 4),
            ):
                torch.testing.assert_close(
                    replay_buffer[layer_offset, slot, :, :4],
                    conv_state[slot, start : start + 2, :],
                )
                assert torch.count_nonzero(replay_buffer[layer_offset, slot, :, 4:]) == 0
            assert torch.count_nonzero(policy.kda_k_cache[layer_offset, slot]) == 0
            assert torch.count_nonzero(policy.kda_g_cache[layer_offset, slot]) == 0
            assert torch.count_nonzero(policy.kda_v_cache[layer_offset, slot]) == 0
            assert torch.count_nonzero(policy.kda_beta_cache[layer_offset, slot]) == 0
            assert policy.prev_num_accepted_tokens[slot] == 0
    assert policy.prev_num_accepted_tokens[0] == 5
    assert policy.prev_num_accepted_tokens[2] == 5


def test_v2_kda_draft_records_seed_disaggregated_generation_slots():
    """Without the per-draft replay caches, seeding a transferred request sets the conv caches at its replay slot from
    the conv state at its recurrent-state slot and clears its draft count there; its drafts' records stay as they are,
    since with no pending drafts none of them is read. The replay slots differ from the state slots and come from a
    pool of another size, and the other replay slots are left alone."""
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr._kda_replay = KDAReplayState(2, draft_records=True)
    mgr._speculative_state = mgr._kda_replay
    mgr.local_num_mamba_layers = 2
    mgr.conv_state_shape = [6, 4]
    mgr.conv_section_dims = [2, 2, 2]
    mgr._request_id_to_state_index = {101: 1, 202: 3}
    replay_slots = {101: 4, 202: 0}
    mgr._kda_replay_region = SimpleNamespace(
        group_id=1,
        has_own_slots=True,
        request_indices=lambda request_ids: [replay_slots[rid] for rid in request_ids],
    )
    mgr._kda_replay.prev_num_accepted_tokens = torch.full((5,), 5, dtype=torch.int32)
    mgr.all_conv_states = [
        torch.arange(4 * 6 * 4, dtype=torch.float32).reshape(4, 6, 4),
        torch.arange(4 * 6 * 4, dtype=torch.float32).reshape(4, 6, 4) + 1000,
    ]

    def dim_contiguous_conv_cache() -> torch.Tensor:
        return torch.full((2, 5, 6, 2), 7.0).transpose(-1, -2)

    mgr._kda_replay.kda_conv_q = dim_contiguous_conv_cache()
    mgr._kda_replay.kda_conv_k = dim_contiguous_conv_cache()
    mgr._kda_replay.kda_conv_v = dim_contiguous_conv_cache()
    mgr._kda_replay.kda_k_cache = None
    mgr._kda_replay.kda_g_cache = None
    mgr._kda_replay.kda_v_cache = None
    mgr._kda_replay.kda_beta_cache = None
    mgr._kda_replay.kda_state_tok = torch.full((2, 5, 3, 2, 1, 2), 7.0)

    mgr._kda_replay._conv_states = tuple(mgr.all_conv_states)
    mgr._kda_replay._conv_section_dims = tuple(mgr.conv_section_dims)
    mgr._kda_replay._committed_window = mgr.conv_state_shape[1]
    mgr.on_state_transfer_complete([101, 202])

    windows = (
        (mgr._kda_replay.kda_conv_q, 0),
        (mgr._kda_replay.kda_conv_k, 2),
        (mgr._kda_replay.kda_conv_v, 4),
    )
    for layer_offset, conv_state in enumerate(mgr.all_conv_states):
        for request_id, state_slot in mgr._request_id_to_state_index.items():
            replay_slot = replay_slots[request_id]
            for replay_buffer, start in windows:
                torch.testing.assert_close(
                    replay_buffer[layer_offset, replay_slot, :, :4],
                    conv_state[state_slot, start : start + 2, :],
                )
                assert torch.count_nonzero(replay_buffer[layer_offset, replay_slot, :, 4:]) == 0
        for replay_buffer, _ in windows:
            assert (replay_buffer[layer_offset, 1:4] == 7.0).all()
    assert mgr._kda_replay.prev_num_accepted_tokens.tolist() == [0, 5, 5, 5, 0]
    assert (mgr._kda_replay.kda_state_tok == 7.0).all()


def test_kda_replay_path_stays_on_with_the_drafts_records():
    """``kda_verify_mode`` follows the replay conv caches: it is ``FUSED_REPLAY`` with the per-draft replay caches
    and with the drafts' records in their place, and ``INTERMEDIATE`` without the replay path."""
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode

    t = torch.zeros(1)
    conv_caches = dict(kda_conv_q=t, kda_conv_k=t, kda_conv_v=t)
    with_caches = KDAReplayLayerCache(
        conv=t,
        temporal=t,
        kda_k_cache=t,
        kda_g_cache=t,
        kda_v_cache=t,
        kda_beta_cache=t,
        **conv_caches,
    )
    with_records = KDAReplayLayerCache(conv=t, temporal=t, kda_state_tok=t, **conv_caches)
    assert with_caches.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    assert with_records.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    assert KDAReplayLayerCache(conv=t, temporal=t).kda_verify_mode is KDAVerifyMode.INTERMEDIATE


def test_v2_kda_replay_seeds_bf16_conv_state_from_disagg_transfer():
    """The conv half of the KDA state crosses ctx->gen in bf16.

    ``extract_mamba_kv_cache_params`` forces the KDA delta-rule (ssm) pool to
    fp32 but leaves the short-convolution pool at the model dtype, so what the
    context rank serializes and the generation rank restores for the conv slot
    is bf16, the same dtype as the replay conv caches the generation rank
    rebuilds from it (k / v / beta replay caches are bf16 too, the gate cache
    fp32). Seeding must copy the restored rows bit for bit, keep the logical
    shape, leave the restored bf16 pool itself untouched so the decode path
    reuses exactly what was transferred, and clear only the draft scratch of
    the seeded slots.
    """
    torch.manual_seed(0)
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.local_num_mamba_layers = 2
    policy = KDAReplayState(num_speculative_tokens=2)
    mgr._kda_replay = policy
    policy._committed_window = 4
    policy._conv_section_dims = (2, 2, 2)
    mgr._request_id_to_state_index = {101: 1, 202: 3}
    policy.prev_num_accepted_tokens = torch.full((4,), 5, dtype=torch.int32)
    # The restored (transferred) conv pool, in the dtype the transceiver moves.
    mgr.all_conv_states = [(torch.randn(4, 6, 4) * 0.1).to(torch.bfloat16) for _ in range(2)]
    policy._conv_states = tuple(mgr.all_conv_states)
    restored = [conv.clone() for conv in mgr.all_conv_states]

    # Same dtypes as _allocate_pool_replay_buffers: bf16 conv / k / v / beta
    # replay caches, fp32 gate cache.
    def dim_contiguous_conv_cache() -> torch.Tensor:
        return torch.full((2, 4, 6, 2), 7.0, dtype=torch.bfloat16).transpose(-1, -2)

    policy.kda_conv_q = dim_contiguous_conv_cache()
    policy.kda_conv_k = dim_contiguous_conv_cache()
    policy.kda_conv_v = dim_contiguous_conv_cache()
    policy.kda_k_cache = torch.full((2, 4, 2, 2), 7.0, dtype=torch.bfloat16)
    policy.kda_g_cache = torch.full((2, 4, 2, 2), 7.0)
    policy.kda_v_cache = torch.full((2, 4, 2, 2), 7.0, dtype=torch.bfloat16)
    policy.kda_beta_cache = torch.full((2, 4, 2, 1), 7.0, dtype=torch.bfloat16)

    mgr.on_state_transfer_complete([101, 202])

    for layer_offset, conv_state in enumerate(mgr.all_conv_states):
        assert conv_state.dtype is torch.bfloat16
        for slot in (1, 3):
            for replay_buffer, start in (
                (policy.kda_conv_q, 0),
                (policy.kda_conv_k, 2),
                (policy.kda_conv_v, 4),
            ):
                # bf16 replay cache, logical shape unchanged by the seeding.
                assert replay_buffer.dtype is torch.bfloat16
                seeded = replay_buffer[layer_offset, slot, :, :4]
                assert seeded.shape == (2, 4)
                # Same dtype on both sides: the restored values are copied bit
                # for bit.
                torch.testing.assert_close(
                    seeded,
                    conv_state[slot, start : start + 2, :],
                    rtol=0,
                    atol=0,
                )
                assert torch.count_nonzero(replay_buffer[layer_offset, slot, :, 4:]) == 0
            assert torch.count_nonzero(policy.kda_k_cache[layer_offset, slot]) == 0
            assert torch.count_nonzero(policy.kda_g_cache[layer_offset, slot]) == 0
            assert torch.count_nonzero(policy.kda_v_cache[layer_offset, slot]) == 0
            assert torch.count_nonzero(policy.kda_beta_cache[layer_offset, slot]) == 0
            assert policy.prev_num_accepted_tokens[slot] == 0
        # Slots no request restored keep their pre-seed contents.
        for slot in (0, 2):
            assert (policy.kda_conv_q[layer_offset, slot] == 7.0).all()
            assert (policy.kda_k_cache[layer_offset, slot] == 7.0).all()
            assert (policy.kda_g_cache[layer_offset, slot] == 7.0).all()
        # The restored bf16 pool is read-only here: plain decode (speculation
        # off) reuses exactly the state the transfer wrote.
        torch.testing.assert_close(conv_state, restored[layer_offset], rtol=0, atol=0)
    assert policy.prev_num_accepted_tokens[0] == 5
    assert policy.prev_num_accepted_tokens[2] == 5


@skip_no_cuda
def test_v2_hybrid_static_dynamic_tree_capacity():
    spec_config = MTPDecodingConfig(
        max_draft_len=6,
        max_total_draft_tokens=31,
        use_dynamic_tree=True,
        dynamic_tree_max_topK=10,
    )
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        spec_config=spec_config,
    )
    try:
        assert isinstance(mgr, NemotronHybridCacheManager)
        assert mgr.intermediate_ssm_states.shape[2] == 32
        assert mgr.intermediate_conv_states.shape[2] == 32
        assert mgr._kv_reserve_draft_tokens == 31
        assert mgr._num_reserved_dummy_slots == 1
        assert mgr.get_replay_state_update_metadata() is None
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize(
    "builder",
    [
        pytest.param(_build_hybrid_with_mamba_layer, marks=pytest.mark.post_merge),
        _build_v2_hybrid_with_mamba_layer,
    ],
    ids=["cpp", "v2"],
)
def test_hybrid_replay_buffers_size_by_tokens_per_gen_step(builder):
    spec_config = _make_wide_spec_config(max_draft_len=2, tokens_per_gen_step=5)
    mgr = builder(
        max_batch_size=4,
        spec_config=spec_config,
        use_replay_state_update=True,
    )
    try:
        replay_metadata = mgr.get_replay_state_update_metadata()
        assert replay_metadata is not None
        assert replay_metadata.replay_step_width == spec_config.tokens_per_gen_step
        assert replay_metadata.replay_history_size == max(
            MIN_REPLAY_HISTORY_SIZE, spec_config.tokens_per_gen_step
        )
        layer_cache = mgr.mamba_layer_cache(0)
        _assert_replay_layer_cache_uses_history_size(
            layer_cache, replay_metadata.replay_history_size
        )
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_gdn_replay_builds_affine_state_layout():
    policy = GDNCachedReplayState(tokens_per_gen_step=4)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=16,
        num_mamba_layers=3,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        conv_state_layout="q_k_v",
        speculative_state=policy,
    )
    try:
        assert isinstance(mgr, Qwen35HybridCacheManager)
        assert mgr.use_gdn_cached_replay_all_layer_commit
        assert policy._state_descriptors is None
        state_strides = policy._state_strides
        assert state_strides is not None
        states = mgr.all_ssm_states
        first_state = states[0]
        expected_layer_stride = (
            states[1].data_ptr() - first_state.data_ptr()
        ) // first_state.element_size()
        assert state_strides == (
            mgr.local_num_mamba_layers,
            expected_layer_stride,
            first_state.stride(0),
        )
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_gdn_replay_all_layer_commit_matches_contiguous_layout():
    from tensorrt_llm._torch.modules.fla.cached_replay import (
        commit_gdn_cached_replay_history_layers,
    )

    batch_size = 16
    policy = GDNCachedReplayState(tokens_per_gen_step=4)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=batch_size,
        num_mamba_layers=3,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        conv_state_layout="q_k_v",
        speculative_state=policy,
    )
    try:
        torch.manual_seed(1234)
        for state in mgr.all_ssm_states:
            state.normal_()
        assert isinstance(policy.old_x, torch.Tensor)
        assert isinstance(policy.old_B, torch.Tensor)
        assert isinstance(policy.old_dt, torch.Tensor)
        policy.old_x.normal_()
        policy.old_B.normal_()
        policy.old_dt.uniform_(-0.2, -0.01)

        positions = torch.arange(batch_size, device="cuda", dtype=torch.int32)
        replay_work_items = torch.stack(
            (
                positions,
                positions,
                torch.full_like(positions, policy.replay_history_size),
                torch.zeros_like(positions),
            ),
            dim=1,
        )
        n_writes = torch.tensor([batch_size], device="cuda", dtype=torch.int32)
        expected = torch.stack(mgr.all_ssm_states)
        commit_gdn_cached_replay_history_layers(
            ssm_states=expected,
            old_u=policy.old_x,
            old_k=policy.old_B,
            old_G=policy.old_dt,
            replay_work_items=replay_work_items,
            n_writes=n_writes,
            history_size=policy.replay_history_size,
        )

        policy.commit_all_layers(
            SimpleNamespace(
                mamba_metadata=SimpleNamespace(
                    replay_num_decodes=batch_size,
                    replay_work_items=replay_work_items,
                    replay_n_writes=n_writes,
                )
            ),
            batch_size,
        )

        torch.testing.assert_close(torch.stack(mgr.all_ssm_states), expected, rtol=0, atol=0)
    finally:
        mgr.shutdown()


def test_v2_gdn_replay_commits_before_advancing_bookkeeping(monkeypatch):
    mgr = object.__new__(Qwen35HybridCacheManager)
    batch_size = 16
    mgr.local_num_mamba_layers = 1
    policy = GDNCachedReplayState(tokens_per_gen_step=4)
    policy.prev_num_accepted_tokens = torch.zeros(batch_size, dtype=torch.int32)
    policy.cache_buf_idx = torch.zeros(batch_size, dtype=torch.int32)
    policy.intermediate_indices = torch.arange(batch_size, dtype=torch.int32)
    mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.zeros(batch_size, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
    )
    policy.intermediate_conv = torch.empty((1, batch_size, 1))
    policy.old_x = torch.empty(0)
    policy.old_B = torch.empty(0)
    policy.old_dt = torch.empty(0)
    policy._state_strides = (1, 0, 0)
    mgr._speculative_state = policy
    mgr.all_ssm_states = [torch.empty(0)]
    mgr.all_conv_states = [torch.empty(0)]
    policy._ssm_states = tuple(mgr.all_ssm_states)
    policy._conv_states = tuple(mgr.all_conv_states)

    events = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.fla.cache_manager.commit_gdn_cached_replay_history_layers",
        lambda **_kwargs: events.append("commit"),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.fla.cache_manager._advance_replay_state",
        lambda *_args, **_kwargs: events.append("advance"),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager._promote_mamba_state_triton",
        lambda *_args, **_kwargs: None,
    )

    mgr._generation_state_indices = torch.arange(64, dtype=torch.int32)
    if not hasattr(mgr, "_dummy_request_mask"):
        mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
            torch.zeros(64, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
        )
    mgr.update_mamba_states(
        SimpleNamespace(
            num_seqs=batch_size,
            num_contexts=0,
            mamba_metadata=SimpleNamespace(
                replay_num_decodes=batch_size,
                replay_active_width=4,
                replay_work_items=torch.empty((batch_size, 4), dtype=torch.int32),
                replay_n_writes=torch.empty(1, dtype=torch.int32),
            ),
        ),
        torch.full((batch_size,), 3, dtype=torch.int32),
        state_indices=torch.arange(batch_size, dtype=torch.int32),
    )

    assert events == ["commit", "advance"]


def test_v2_hybrid_replay_update_skips_dummy_and_padding_rows(monkeypatch):
    mgr = object.__new__(NemotronHybridCacheManager)
    mgr.local_num_mamba_layers = 1
    mgr._request_id_to_state_index = {
        100: 0,
        101: 1,
        102: 2,
        103: 3,
    }
    mgr._request_id_to_is_dummy = {
        100: False,
        101: False,
        102: True,
        103: False,
    }
    policy = ReplayHistory(tokens_per_gen_step=5)
    mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.zeros(4, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
    )
    mgr._dummy_request_mask_host = torch.zeros(4, dtype=torch.bool)
    policy.prev_num_accepted_tokens = torch.full((4,), 13, dtype=torch.int32)
    policy.cache_buf_idx = torch.ones(4, dtype=torch.int32)
    policy.intermediate_indices = torch.arange(4, dtype=torch.int32)
    policy.intermediate_conv = torch.empty((1, 4, 1))
    mgr._speculative_state = policy
    mgr.all_ssm_states = []
    mgr.all_conv_states = [torch.empty(0)]
    policy._ssm_states = tuple(mgr.all_ssm_states)
    policy._conv_states = tuple(mgr.all_conv_states)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager._promote_mamba_state_triton",
        lambda *args, **kwargs: None,
    )

    request_ids = [100, 101, 102, 103]
    state_indices = torch.tensor(
        mgr.get_state_indices(request_ids, [False, False, False, True]),
        dtype=torch.int32,
    )
    assert mgr._dummy_request_mask.tolist() == [False, False, True, True]

    mgr._generation_state_indices = torch.arange(64, dtype=torch.int32)
    if not hasattr(mgr, "_dummy_request_mask"):
        mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
            torch.zeros(64, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
        )
    mgr.update_mamba_states(
        SimpleNamespace(num_seqs=4, num_contexts=1),
        torch.tensor([1, 3, 3, 3], dtype=torch.int32),
        state_indices=state_indices,
    )

    assert policy.prev_num_accepted_tokens.tolist() == [13, 3, 13, 13]
    assert policy.cache_buf_idx.tolist() == [1, 0, 1, 1]


def test_v2_hybrid_dynamic_tree_promotes_accepted_leaf_state(monkeypatch):
    mgr = object.__new__(NemotronHybridCacheManager)
    mgr.local_num_mamba_layers = 1
    policy = Mamba2State()
    policy.intermediate_indices = torch.arange(2, dtype=torch.int32)
    policy.intermediate_ssm = torch.empty((1, 2, 8))
    policy.intermediate_conv = torch.empty((1, 2, 8))
    mgr._speculative_state = policy
    mgr.all_ssm_states = [torch.empty(0)]
    mgr.all_conv_states = [torch.empty(0)]
    policy._ssm_states = tuple(mgr.all_ssm_states)
    policy._conv_states = tuple(mgr.all_conv_states)

    promoted_positions = []

    def capture_promoted_position(_dst, _src, _src_indices, positions, _dst_indices):
        promoted_positions.append(positions.clone())

    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager._promote_mamba_state_triton",
        capture_promoted_position,
    )

    mgr._generation_state_indices = torch.arange(64, dtype=torch.int32)
    if not hasattr(mgr, "_dummy_request_mask"):
        mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
            torch.zeros(64, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
        )
    mgr.update_mamba_states(
        SimpleNamespace(num_seqs=3, num_contexts=1),
        torch.tensor([1, 2, 3], dtype=torch.int32),
        state_indices=torch.tensor([9, 10, 11], dtype=torch.int32),
        accepted_leaf_positions=torch.tensor([4, 7], dtype=torch.int64),
    )

    assert len(promoted_positions) == 2
    assert all(
        torch.equal(positions, torch.tensor([4, 7], dtype=torch.int32))
        for positions in promoted_positions
    )


@pytest.mark.post_merge
@skip_no_cuda
@pytest.mark.parametrize(
    "mamba_ssm_cache_dtype",
    [torch.float16, torch.float32, torch.bfloat16],
)
def test_cpp_hybrid_passes_per_window_pool_dtypes_for_nvfp4_kv_cache(
    mamba_ssm_cache_dtype,
):
    mgr = _build_hybrid_with_mamba_layer(
        dtype=DataType.NVFP4,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
    )
    recurrent_pool_dtype = torch_dtype_to_binding(mamba_ssm_cache_dtype)

    expected_dtypes = [
        (LinearCacheType.RECURRENT_STATES.value, recurrent_pool_dtype),
        (128, DataType.NVFP4),
    ]
    assert [
        (config.window_size, config.dtype) for config in mgr.pool_configurations
    ] == expected_dtypes
    assert [
        (config.window_size, config.dtype) for config in mgr.impl.pool_configurations
    ] == expected_dtypes
    assert mgr._layer_to_pool_idx == {0: 0, 1: 1}
    assert mgr.recurrent_states_pool_index == 0
    assert mgr.impl.get_recurrent_states_pool().dtype == mamba_ssm_cache_dtype

    compact_scale_pointers = mgr.impl.get_block_scale_pool_pointers()
    assert mgr.impl.get_block_pool_pointers().shape == (2, 2)
    assert compact_scale_pointers.shape == (1, 2)
    assert mgr.kv_cache_pool_pointers.shape == (2, 2, 2)
    assert torch.count_nonzero(mgr.kv_cache_pool_pointers[0, :, 1]) == 0
    assert torch.equal(mgr.kv_cache_pool_pointers[1, :, 1], compact_scale_pointers[0])


@pytest.mark.post_merge
@skip_no_cuda
def test_cpp_hybrid_merges_compact_scale_rows_with_unmanaged_layers():
    mgr = _build_hybrid_with_mamba_layer(
        dtype=DataType.NVFP4,
        mamba_layer_mask=[True, False, True, False],
        attention_layer_mask=[False, False, False, True],
    )

    assert mgr.pp_layers == [0, 2, 3]
    recurrent_window = LinearCacheType.RECURRENT_STATES.value
    assert mgr.max_attention_window_vec == [
        recurrent_window,
        recurrent_window,
        mgr.max_seq_len,
    ]
    assert mgr.kv_cache_pool_mapping[:, 0].tolist() == [0, 0, 1]
    compact_scale_pointers = mgr.impl.get_block_scale_pool_pointers()
    assert compact_scale_pointers.shape == (1, 2)
    assert mgr.kv_cache_pool_pointers.shape == (2, 2, 2)
    assert torch.count_nonzero(mgr.kv_cache_pool_pointers[0, :, 1]) == 0
    assert torch.equal(mgr.kv_cache_pool_pointers[1, :, 1], compact_scale_pointers[0])


@pytest.mark.post_merge
@skip_no_cuda
def test_cpp_hybrid_recurrent_pool_reserves_cuda_graph_padding_slot():
    """Without spec decoding, the recurrent-state snapshot pool must
    have at least max_batch_size + 1 slots — one extra for the
    CUDA-graph padding sentinel (CUDA_GRAPH_DUMMY_REQUEST_ID). Without
    it, the padding sentinel evicts live recurrent state under load."""
    max_batch_size = 4
    mgr = _build_hybrid_with_mamba_layer(spec_config=None, max_batch_size=max_batch_size)
    recurrent_primary, _ = mgr.blocks_per_window[LinearCacheType.RECURRENT_STATES.value]
    assert recurrent_primary >= max_batch_size + 1, (
        f"recurrent-state pool has {recurrent_primary} slots, "
        f"need >= max_batch_size + 1 = {max_batch_size + 1} to host the "
        f"CUDA-graph padding sentinel without evicting live state"
    )


@pytest.mark.post_merge
@skip_no_cuda
def test_cpp_hybrid_recurrent_pool_reserves_draft_len_sentinel_slots():
    """With spec decoding, CUDAGraphRunner._get_padded_batch issues a
    distinct dummy request id for each runtime_draft_len in
    [0, max_draft_len], so the recurrent-state snapshot pool must reserve
    one slot per draft length on top of the CUDA-graph padding slot."""
    max_batch_size, max_draft_len = 4, 2
    spec_config = MTPDecodingConfig(max_draft_len=max_draft_len)
    mgr = _build_hybrid_with_mamba_layer(spec_config=spec_config, max_batch_size=max_batch_size)
    recurrent_primary, _ = mgr.blocks_per_window[LinearCacheType.RECURRENT_STATES.value]
    expected_min = max_batch_size + 1 + max_draft_len
    assert recurrent_primary >= expected_min, (
        f"recurrent-state pool has {recurrent_primary} slots, "
        f"need >= max_batch_size + 1 + max_draft_len = {expected_min} so "
        f"per-draft-len sentinels don't collide with live state"
    )


def _build_hybrid_with_mamba_layer_pp(
    spec_config=None, max_batch_size=4, enable_block_reuse=False, pp_size=2
):
    """Same as ``_build_hybrid_with_mamba_layer`` but with ``pp_size`` >= 1.

    Uses ``world_size = pp_size`` and ``rank = 0`` so the real C++ KVCacheManager
    still goes through its single-process path while the Python pool-sizing
    code sees ``mapping.pp_size > 1``. Constructs ``pp_size * 2`` total layers
    (alternating mamba/attn) so that each PP slice has both a mamba and an
    attention layer — otherwise some ranks would hit a slope=0 edge case in
    the affine memory model when block reuse is disabled.
    """
    pairs = pp_size  # one (mamba, attn) pair per PP stage so every rank has both kinds
    mamba_mask = [True, False] * pairs
    attn_mask = [False, True] * pairs
    mamba_num_layers = sum(mamba_mask)
    num_layers = sum(attn_mask)
    mapping = Mapping(world_size=pp_size, rank=0, tp_size=1, pp_size=pp_size)
    kv_cache_config = KvCacheConfig(max_tokens=512, enable_block_reuse=enable_block_reuse)
    return CppMambaHybridCacheManager(
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_n_groups=1,
        mamba_head_dim=8,
        mamba_num_layers=mamba_num_layers,
        mamba_layer_mask=mamba_mask,
        mamba_cache_dtype=torch.float16,
        mamba_ssm_cache_dtype=torch.float16,
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheTypeCpp.SELF,
        num_layers=num_layers,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=max_batch_size,
        mapping=mapping,
        spec_config=spec_config,
        layer_mask=attn_mask,
    )


# Skip when running under pytest --run-ray (sets TLLM_DISABLE_MPI=1). In that
# mode ``Mapping`` resolves to ``DeviceMeshTopology``, whose ``pp_rank``
# requires torch.distributed initialisation that isn't available in this
# single-process unit test. The pp-sharding behaviour exercised here is
# orthogonal to the Ray orchestrator.
_skip_under_ray = pytest.mark.skipif(
    os.environ.get("TLLM_DISABLE_MPI") == "1",
    reason="pp_size>1 helper builds Mapping with world_size>1 which needs "
    "torch.distributed under TLLM_DISABLE_MPI=1 (Ray) sessions",
)


@pytest.mark.post_merge
@_skip_under_ray
@skip_no_cuda
@pytest.mark.parametrize("pp_size", [2, 4])
def test_cpp_hybrid_recurrent_pool_scales_with_pp_size(pp_size):
    """With pipeline parallelism, multiple microbatches are in-flight on the
    same rank concurrently, each holding up to ``max_batch_size`` sequences'
    Mamba state. The recurrent-state pool must therefore size for
    ``max_batch_size * pp_size`` live slots (plus the CUDA-graph padding
    sentinel). Without this scaling, the first inference batch under PP>1
    trips ``No free block found`` once requests beyond the first microbatch
    enter the pool (cf. TestNemotronV3Super::test_nvfp4_parallelism[TP4_PP2]).
    """
    max_batch_size = 4
    mgr = _build_hybrid_with_mamba_layer_pp(
        spec_config=None, max_batch_size=max_batch_size, pp_size=pp_size
    )
    recurrent_primary, _ = mgr.blocks_per_window[LinearCacheType.RECURRENT_STATES.value]
    expected_min = max_batch_size * pp_size + 1
    assert recurrent_primary >= expected_min, (
        f"recurrent-state pool has {recurrent_primary} slots with pp_size={pp_size}, "
        f"need >= max_batch_size * pp_size + 1 = {expected_min} so concurrent "
        f"in-flight microbatches don't exhaust live-state slots"
    )


@pytest.mark.post_merge
@skip_no_cuda
def test_cpp_hybrid_recurrent_pool_floor_with_block_reuse():
    """With block reuse enabled, the block-reuse branch must not drop the
    live-state + CUDA-graph-padding floor.

    With max_batch_size=4, periodic_snapshot_interval=256, max_tokens=512:
      naive: max_snapshots = 512 // 256 = 2  (drops live-state floor!)
      fixed: max_snapshots = max(2, 4 + 1) = 5
    """
    max_batch_size = 4
    mgr = _build_hybrid_with_mamba_layer(
        spec_config=None,
        max_batch_size=max_batch_size,
        enable_block_reuse=True,
        periodic_snapshot_interval=256,
    )
    recurrent_primary, _ = mgr.blocks_per_window[LinearCacheType.RECURRENT_STATES.value]
    assert recurrent_primary >= max_batch_size + 1, (
        f"recurrent-state pool has {recurrent_primary} slots with block reuse enabled, "
        f"need >= max_batch_size + 1 = {max_batch_size + 1} to prevent the padding "
        f"sentinel from evicting live recurrent state"
    )


@pytest.mark.post_merge
@skip_no_cuda
def test_cpp_hybrid_dry_run_recurrent_pool_additive_with_block_reuse():
    """Dry-run path (is_estimating_kv_cache=True) under block reuse must
    keep the live-state floor *plus* room for snapshots, not collapse to
    max(snapshots, live). With max_batch_size=4, interval=256, max_tokens=512:
      old:  max_snapshots = max(512//256, 4)         = 4   (no headroom for snapshots)
      new:  max_snapshots = 4 + 512//256             = 6   (live + snapshots)
    """
    max_batch_size = 4
    mgr = _build_hybrid_with_mamba_layer(
        spec_config=None,
        max_batch_size=max_batch_size,
        enable_block_reuse=True,
        periodic_snapshot_interval=256,
        is_estimating_kv_cache=True,
    )
    recurrent_primary, _ = mgr.blocks_per_window[LinearCacheType.RECURRENT_STATES.value]
    # 4 live state slots + 2 reuse snapshots = 6.
    expected_min = max_batch_size + (512 // 256)
    assert recurrent_primary >= expected_min, (
        f"dry-run recurrent-state pool has {recurrent_primary} slots, "
        f"need >= live_state + reuse_snapshots = {expected_min}; the old "
        f"max(reuse, live) formula dropped reuse headroom"
    )


# ---------------------------------------------------------------------------
# CppMambaHybridCacheManager: rank with zero local mamba layers
#
# Regression test for the early-exit path added when a rank ends up with no
# mamba layers (e.g. under PP sharding when all mamba layers fall on other
# ranks). On that path, the constructor must:
#   - call the real parent KVCacheManager with the union layer_mask and
#     num_layers=num_layers (not mamba_num_layers + num_layers),
#   - skip allocating any mamba-only state, and
#   - leave self.requests = [] so Mamba-only hooks and metadata preparation
#     can no-op without touching uninitialized state.
#
# We exercise the same Python branch with world_size=1 (so the real C++
# KVCacheManager init doesn't need MPI) and a layer mask that contains zero
# mamba layers.
# ---------------------------------------------------------------------------


def _build_zero_mamba_hybrid(
    enable_block_reuse=False,
    periodic_snapshot_interval=256,
):
    """Construct a real CppMambaHybridCacheManager whose this-rank slice has
    no mamba layers. world_size=1 / pp_size=1 keeps the real parent
    KVCacheManager off the MPI path."""
    # [other, other, full_attn, full_attn]
    mamba_mask = [False, False, False, False]
    attn_mask = [False, False, True, True]
    mamba_num_layers = sum(mamba_mask)  # 0
    num_layers = sum(attn_mask)  # 4

    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    # Cap KV pool size so the real C++ allocator only takes a tiny slice of
    # GPU memory; we don't actually use the cache.
    kv_cache_config = KvCacheConfig(
        max_tokens=128,
        enable_block_reuse=enable_block_reuse,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=periodic_snapshot_interval),
    )

    mgr = CppMambaHybridCacheManager(
        # mamba cache parameters — values are unused on the early-exit path
        # but must be type-valid.
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_n_groups=1,
        mamba_head_dim=8,
        mamba_num_layers=mamba_num_layers,
        mamba_layer_mask=mamba_mask,
        mamba_cache_dtype=torch.float16,
        mamba_ssm_cache_dtype=torch.float16,
        # kv cache parameters
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheTypeCpp.SELF,
        num_layers=num_layers,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_num_tokens=96,
        max_batch_size=2,
        mapping=mapping,
        spec_config=None,
        layer_mask=attn_mask,
    )
    return mgr


@pytest.mark.post_merge
@skip_no_cuda
def test_cpp_hybrid_zero_local_mamba_layers():
    """End-to-end: real parent KVCacheManager + real early-exit. Verifies
    early-exit invariants on the manager state and that Mamba hooks and
    metadata preparation do not touch uninitialized Mamba-only state."""
    mgr = _build_zero_mamba_hybrid(
        enable_block_reuse=True,
        periodic_snapshot_interval=64,
    )

    # Early-exit indicators.
    assert mgr.local_num_mamba_layers == 0
    assert mgr.mamba_pp_layers == []
    assert mgr.requests == []
    assert mgr.pp_layers == [2, 3]

    # Parent KVCacheManager was really initialized. self.impl is the C++
    # KVCacheManagerCpp object; blocks_per_window is set up by it.
    assert hasattr(mgr, "impl")
    assert hasattr(mgr, "blocks_per_window")
    # Parent saw num_layers = num_layers (4), not mamba_num_layers + num_layers.
    # On the early-exit branch, num_layers is forwarded as-is.
    assert mgr.num_layers == 4
    assert mgr.num_local_layers == 2
    assert mgr.max_num_tokens == 96
    assert all(
        config.window_size != LinearCacheType.RECURRENT_STATES.value
        for config in mgr.pool_configurations
    )
    assert all(
        config.window_size != LinearCacheType.RECURRENT_STATES.value
        for config in mgr.impl.pool_configurations
    )

    # No mamba-only state was allocated.
    for attr in (
        "ssm_state_shape",
        "conv_state_shape",
        "mamba_layer_offsets",
        "cuda_state_indices",
        "host_block_offsets",
        "recurrent_states_pool_index",
    ):
        assert not hasattr(mgr, attr), f"{attr} must not be set on the zero-mamba early-exit path"
    # Parent must not have been told to treat this as linear attention.
    assert mgr.is_linear_attention is False

    # The scheduler hook is still advertised on ranks without local Mamba
    # layers, so its inputs must be initialized with the same interval as
    # Mamba-owning PP ranks to keep their scheduling decisions aligned.
    assert mgr.kv_cache_config.enable_block_reuse is True
    assert mgr.linear_attention_metadata.states_snapshot_interval == 64
    request = SimpleNamespace(prompt_len=150, expect_snapshot_points=[])
    mgr.prepare_expect_snapshot_points([request])
    assert request.expect_snapshot_points == [64, 128]
    # The shared interval must not make this attention-only rank consult its
    # nonexistent recurrent-state pool and report zero KV capacity.
    attention_capacity = KVCacheManager.get_num_available_tokens(mgr, 128)
    assert attention_capacity > 0
    assert mgr.get_num_available_tokens(128) == attention_capacity

    # Guards on the three mamba-only methods must turn them into no-ops
    # instead of crashing on the missing state above.
    empty_batch = ScheduledRequests()
    mgr.prepare_resources(empty_batch)  # super() runs, then guard returns
    mgr.update_mamba_states(attn_metadata=None, num_accepted_tokens=None, state_indices=None)
    mgr._setup_state_indices()

    metadata = Mamba2Metadata(max_batch_size=1, chunk_size=8)
    seq_lens = torch.tensor([8], dtype=torch.int32)
    metadata.prepare(
        (
            SimpleNamespace(
                seq_lens=seq_lens,
                seq_lens_cuda=seq_lens.cuda(),
                num_contexts=1,
                num_ctx_tokens=8,
                kv_cache_manager=mgr,
                request_ids=[123],
                kv_cache_params=SimpleNamespace(
                    num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int32)
                ),
            )
        )
    )
    assert metadata.state_indices[0].item() == 0


@skip_no_cuda
def test_v2_stack_state_views_detects_affine_layout():
    pool = torch.zeros(3, 4, 8, device="cuda")
    layers = [pool[i] for i in range(3)]

    stacked = _stack_state_views(layers)

    assert stacked.shape == (3, 4, 8)
    stacked[2, 1, 3] = 5.0
    assert layers[2][1, 3] == 5.0


def test_v2_stack_state_views_rejects_non_affine_layout():
    pool = torch.zeros(4, 4, 8)
    stack = _stack_state_views

    assert stack([pool[0], pool[1], pool[3]]) is None
    assert stack([pool[0], torch.zeros(5, 8)]) is None
    assert stack([]) is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_no_cuda)])
def test_v2_kda_admission_slot_updates_without_sync(device):
    """Disagg GEN admission resets, relocates and seeds KDA replay slots; on CUDA none of it may
    synchronize the stream (the previous step is still queued)."""
    num_slots, num_layers, num_spec, dim, window = 8, 2, 2, 2, 3
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    policy = KDAReplayState(num_spec)
    mgr._kda_replay = policy
    mgr._speculative_state = policy
    mgr.local_num_mamba_layers = num_layers
    policy.prev_num_accepted_tokens = torch.arange(
        1, num_slots + 1, dtype=torch.int32, device=device
    )
    # Stale device indices: the reset must take its slots from _host_state_indices.
    mgr._state_indices_buffer = DeviceCopyBuffer(
        torch.full((num_slots,), 7, dtype=torch.int32, device=device),
        site=CopySite.RECURRENT_STATE_INDICES,
    )
    mgr._host_state_indices = torch.tensor([5, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    mgr._request_id_to_state_index = {10: 4, 11: 2}
    mgr.conv_state_shape = [3 * dim, window]
    mgr.conv_section_dims = [dim] * 3
    mgr.all_conv_states = [
        torch.randn(num_slots, 3 * dim, window, device=device) for _ in range(num_layers)
    ]
    policy.kda_conv_q, policy.kda_conv_k, policy.kda_conv_v = (
        torch.randn(num_layers, num_slots, dim, window + num_spec, device=device) for _ in range(3)
    )
    policy.kda_k_cache, policy.kda_g_cache, policy.kda_v_cache, policy.kda_beta_cache = (
        torch.randn(num_layers, num_slots, num_spec, dim, device=device) for _ in range(4)
    )

    policy._conv_states = tuple(mgr.all_conv_states)
    policy._conv_section_dims = tuple(mgr.conv_section_dims)
    policy._committed_window = window

    previous_mode = None
    if device == "cuda":
        torch.cuda.synchronize()
        previous_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
    try:
        mgr._reset_context_mamba_slots(2)
        policy.reset_slots(torch.tensor([3]), [3])
        policy.relocate_slots([1], [6])
        mgr.seed_kda_replay_caches_for_disagg_gen([10, 11])
    finally:
        if previous_mode is not None:
            torch.cuda.set_sync_debug_mode(previous_mode)

    # Reset 5, 1 and 3; slot 6 takes slot 1's (reset) count; seeding resets 4 and 2; 7 untouched.
    assert policy.prev_num_accepted_tokens.tolist() == [1, 0, 0, 0, 0, 0, 0, 8]


@skip_no_cuda
@pytest.mark.parametrize("kda_replay_num_spec", [2, None])
def test_v2_kda_draft_records_replace_the_replay_caches(kda_replay_num_spec):
    """On the KDA replay path, ``kda_draft_records`` allocates the fp32 records of every draft of each slot (vn,
    beta * k, decay), per layer, in place of the per-draft replay caches; the conv caches and the replay path stay.
    Without the replay path it allocates nothing."""
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        num_mamba_layers=2,
        spec_config=MTPDecodingConfig(max_draft_len=2),
        conv_state_layout="q_k_v",
        mamba_d_conv=5,
        mamba_num_heads=6,
        mamba_n_groups=6,
        mamba_ssm_cache_dtype=torch.float32,
        kda_replay_num_spec=kda_replay_num_spec,
        kda_draft_records=True,
    )
    try:
        assert isinstance(mgr, KimiK3HybridCacheManager)
        if kda_replay_num_spec is None:
            assert getattr(mgr, "kda_state_tok", None) is None
            assert not mgr.keeps_kda_draft_records
            return
        assert mgr.keeps_kda_draft_records
        assert set(mgr._kda_replay_layout()) == {
            "kda_conv_q",
            "kda_conv_k",
            "kda_conv_v",
            "kda_state_tok",
        }
        # A KVCM state buffer of the SSM layers, kept out of disaggregated transfers like the other replay buffers.
        assert DataRole("kda_state_tok") in mgr.get_disagg_ignored_roles()
        assert len(mgr.kda_state_tok) == 2
        for layer_idx in range(2):
            layer_cache = _layer_cache_as(mgr, layer_idx, KDAReplayLayerCache)
            cache_size = layer_cache.prev_num_accepted_tokens.shape[0]
            from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode

            assert layer_cache.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
            assert layer_cache.uniform_verify_steps == 3
            assert layer_cache.kda_conv_q.shape == (cache_size, 48, 6)
            assert layer_cache.kda_k_cache is None
            assert layer_cache.kda_g_cache is None
            assert layer_cache.kda_v_cache is None
            assert layer_cache.kda_beta_cache is None
            states = layer_cache.kda_state_tok
            num_heads, _, head_dim = layer_cache.temporal.shape[1:]
            assert states.shape == (cache_size, 3, 2, num_heads, head_dim)
            assert states.dtype is torch.float32
            assert states.data_ptr() == mgr.kda_state_tok[layer_idx].data_ptr()
            # The records' replay addresses a slot by its stride and reads its records contiguously.
            assert states[0].is_contiguous()
    finally:
        mgr.shutdown()
    # Released with the other replay buffers.
    assert mgr.kda_state_tok is None


@pytest.mark.cpu_only
def test_padded_decode_reuses_the_forward_dummy_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three scheduled rows and a fourth graph row keep one forward mask across steps."""
    mgr = object.__new__(Qwen35HybridCacheManager)
    mgr.local_num_mamba_layers = 1
    mgr.ssm_layer_group_id = 0
    mgr._request_id_to_state_index = {CUDA_GRAPH_DUMMY_REQUEST_ID: 3}
    mgr._request_id_to_is_dummy = {}
    mgr._host_state_indices = torch.zeros(4, dtype=torch.int32)
    mgr._dummy_request_mask_host = torch.zeros(4, dtype=torch.bool)
    mgr._state_indices_buffer = DeviceCopyBuffer(
        torch.zeros_like(mgr._host_state_indices), site=CopySite.RECURRENT_STATE_INDICES
    )
    mgr._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.zeros_like(mgr._dummy_request_mask_host), site=CopySite.RECURRENT_DUMMY_MASK
    )
    requests = [SimpleNamespace(py_request_id=i, is_dummy=False) for i in range(3)]
    mgr.kv_cache_map = {i: _SlotCache(i) for i in range(3)}
    padded_ids = [0, 1, 2, CUDA_GRAPH_DUMMY_REQUEST_ID]
    flags = [False, False, False, True]
    updates = Mock(wraps=mgr._dummy_request_mask_buffer.update)
    monkeypatch.setattr(mgr._dummy_request_mask_buffer, "update", updates)

    for _ in range(2):
        mgr._setup_state_indices(requests)
        assert mgr.get_state_indices(padded_ids, flags) == [0, 1, 2, 3]
        assert mgr._dummy_request_mask.tolist() == flags
        assert updates.call_count == 2

    assert mgr.get_state_indices([0, 1, 2]) == [0, 1, 2]
    assert not mgr._dummy_request_mask.any()


@skip_no_cuda
def test_v2_state_index_setup_skips_unchanged_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated setup skips uploads, but a reordered or padded forward must see its own mask."""
    mgr = _build_v2_hybrid_with_mamba_layer(
        spec_config=MTPDecodingConfig(max_draft_len=2),
        conv_state_layout="q_k_v",
        mamba_n_groups=4,
        mamba_ssm_cache_dtype=torch.float32,
        kda_replay_num_spec=2,
    )
    live = SimpleNamespace(py_request_id=101, is_dummy=False)
    padding = SimpleNamespace(py_request_id=202, is_dummy=True)
    padding_cache = _SlotCache(1)
    mgr.kv_cache_map.update({101: _SlotCache(0), 202: padding_cache})
    slots = Mock(wraps=mgr._state_indices_buffer.update)
    mask = Mock(wraps=mgr._dummy_request_mask_buffer.update)
    monkeypatch.setattr(mgr._state_indices_buffer, "update", slots)
    monkeypatch.setattr(mgr._dummy_request_mask_buffer, "update", mask)
    try:
        mgr._setup_state_indices([live, padding])
        torch.cuda.synchronize()
        assert mgr.cuda_state_indices[:2].tolist() == [0, 1]
        assert mgr._dummy_request_mask[:2].tolist() == [False, True]

        slots.reset_mock()
        mask.reset_mock()
        mgr._setup_state_indices([live, padding])
        assert mgr.get_state_indices([101, 202]) == [0, 1]
        slots.assert_not_called()
        mask.assert_not_called()

        assert mgr.get_state_indices([202, 101]) == [1, 0]
        assert mgr._dummy_request_mask[:2].tolist() == [True, False]
        assert mgr.get_state_indices([101, 202], [True, False]) == [0, 1]
        assert mgr._dummy_request_mask[:2].tolist() == [True, True]
        assert mgr.get_state_indices([101]) == [0]
        assert not mgr._dummy_request_mask.any()
        mgr._setup_state_indices([live, padding])
        assert mgr.get_state_indices([101, 202]) == [0, 1]
        assert mgr._dummy_request_mask[:2].tolist() == [False, True]
        mask.reset_mock()

        padding.is_dummy = False
        mgr._setup_state_indices([live, padding])
        mask.assert_called_once()
        assert mgr._dummy_request_mask[:2].tolist() == [False, False]

        slots.reset_mock()
        padding_cache.slot = 2
        mgr._setup_state_indices([live, padding])
        torch.cuda.synchronize()
        slots.assert_called_once()
        assert mgr.cuda_state_indices[:2].tolist() == [0, 2]
        assert mgr._dummy_request_mask[:2].tolist() == [False, False]
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_kda_replay_allocates_logical_slot_caches():
    spec_config = MTPDecodingConfig(max_draft_len=2)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=4,
        num_mamba_layers=2,
        spec_config=spec_config,
        conv_state_layout="q_k_v",
        mamba_d_conv=5,
        mamba_num_heads=6,
        mamba_n_groups=6,
        mamba_ssm_cache_dtype=torch.float32,
        kda_replay_num_spec=2,
    )
    try:
        assert isinstance(mgr, KimiK3HybridCacheManager)
        assert mgr.intermediate_ssm_states is None
        assert mgr.intermediate_conv_states is None
        assert mgr.intermediate_state_indices.shape == (4,)
        assert not hasattr(mgr, "get_replay_state_update_metadata")

        layer_cache = _layer_cache_as(mgr, 0, KDAReplayLayerCache)
        # The replay caches have replay slots of their own.
        cache_size = layer_cache.prev_num_accepted_tokens.shape[0]
        assert layer_cache.kda_conv_q.shape == (cache_size, 48, 6)
        assert layer_cache.kda_conv_k.shape == (cache_size, 48, 6)
        assert layer_cache.kda_conv_v.shape == (cache_size, 48, 6)
        assert layer_cache.kda_conv_q.dtype is torch.bfloat16
        assert layer_cache.kda_conv_q.stride(-2) == 1
        assert layer_cache.kda_k_cache.shape == (cache_size, 2, 48)
        assert layer_cache.kda_g_cache.shape == (cache_size, 2, 48)
        assert layer_cache.kda_v_cache.shape == (cache_size, 2, 48)
        # Six bf16 heads are 12 bytes, so the row is padded to 16 (stride 8)
        # to keep every nested per-draft view 16-byte aligned for CuTe.
        assert layer_cache.kda_beta_cache.shape == (cache_size, 2, 6)
        assert layer_cache.kda_beta_cache.stride(-2) == 8
        for layer_idx in range(2):
            for slot_idx in range(cache_size):
                for draft_idx in range(2):
                    assert (
                        _layer_cache_as(mgr, layer_idx, KDAReplayLayerCache)
                        .kda_beta_cache[slot_idx, draft_idx]
                        .data_ptr()
                        % _KDA_BETA_CACHE_ALIGNMENT_BYTES
                        == 0
                    )
        assert layer_cache.kda_k_cache.dtype is torch.bfloat16
        assert layer_cache.kda_g_cache.dtype is torch.float32
        assert layer_cache.kda_v_cache.dtype is torch.bfloat16
        assert layer_cache.kda_beta_cache.dtype is torch.bfloat16
        assert layer_cache.prev_num_accepted_tokens.dtype == torch.int32
        assert layer_cache.prev_num_accepted_tokens.shape == (cache_size,)
        assert layer_cache.prev_num_accepted_tokens is (
            _layer_cache_as(mgr, 1, KDAReplayLayerCache).prev_num_accepted_tokens
        )
        assert not hasattr(layer_cache, "intermediate_ssm")
        assert not hasattr(layer_cache, "intermediate_conv_window")
        assert layer_cache.kda_state_tok is None
        from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode

        assert not mgr.keeps_kda_draft_records
        assert layer_cache.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    finally:
        mgr.shutdown()


def _kda_draft_record_build_config(quota, initial_pool_ratio=None):
    return KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=quota)],
        layers=_base_attention_layer_configs(2),
        initial_pool_ratio=initial_pool_ratio,
    )


@pytest.mark.parametrize("pool_sizing", ["typical_step", "block_reuse", "pool_ratio"])
def test_v2_kda_draft_records_take_private_replay_slots(pool_sizing):
    """The drafts' records replace the k / g / v / beta caches in the replay region: PRIVATE slots of the fixed replay
    pool, as many as without the records. The REQUIRED recurrent region beside it holds the state and conv planes
    alone. However the recurrent pool is sized (by the typical step, with block reuse, or by a pool_ratio), the build
    keeps the GPU quota and lays both regions out on the KDA layer, which keeps no buffers of its own."""
    enable_block_reuse = pool_sizing == "block_reuse"
    mgr = _v2_kda_draft_record_manager(
        kda_draft_records=True, enable_block_reuse=enable_block_reuse
    )
    plain = _v2_kda_draft_record_manager(
        kda_draft_records=False, enable_block_reuse=enable_block_reuse
    )
    fixed_slots = math.ceil(mgr._index_mapper_capacity / mgr.kv_cache_config.max_util_for_resume)
    for manager in (mgr, plain):
        assert [region.name for region in manager.region_layout.regions] == [
            RECURRENT_STATE_REGION,
            REPLAY_STATE_REGION,
        ]
        assert manager._mamba_state_bytes_per_slot() == manager.ssm_bytes + manager.conv_bytes
        region = manager.region_layout.region(REPLAY_STATE_REGION)
        assert region.fixed_slot_count == fixed_slots
        assert manager._fixed_region_quota() == fixed_slots * region.bytes_per_slot()
    records = 3 * 2 * 8 * 256 * 4
    replay_planes = {
        str(plane.role): plane.page_bytes
        for layer in mgr.region_layout.region(REPLAY_STATE_REGION).layers
        for plane in layer.planes
    }
    assert replay_planes["kda_state_tok"] == records
    assert not set(replay_planes) & set(_KDA_REPLAY_BUFFERS[3:])
    assert mgr._kda_replay_region.bytes_per_slot == sum(replay_planes.values())
    plain_planes = plain.region_layout.region(REPLAY_STATE_REGION).layers[0].planes
    replaced_bytes = sum(
        plane.page_bytes for plane in plain_planes if str(plane.role) in _KDA_REPLAY_BUFFERS[3:]
    )
    assert mgr._kda_replay_region.bytes_per_slot == (
        plain._kda_replay_region.bytes_per_slot - replaced_bytes + records
    )

    quota = 128 << 20
    # Recurrent state, attention, then the fixed replay region.
    pool_ratio = [0.2, 0.7, 0.1] if pool_sizing == "pool_ratio" else None
    built = mgr._lay_out_regions(
        mgr._build_cache_config(_kda_draft_record_build_config(quota, pool_ratio))
    )
    if pool_ratio is not None:
        assert built.initial_pool_ratio == pytest.approx([0.7, 0.2, 0.1])
    assert built.cache_tiers[0].quota == quota
    assert isinstance(built.layers[0], SsmLayerConfig) and not built.layers[0].buffers
    regions = {region.name: region for region in built.regions}
    recurrent = regions[RECURRENT_STATE_REGION]
    assert recurrent.reuse_policy == ReusePolicy.REQUIRED
    assert recurrent.fixed_slot_count is None
    assert [(int(b.layer_id), str(b.buffer.role)) for b in recurrent.buffers] == [
        (0, "ssm_state"),
        (0, "conv_state"),
    ]
    assert regions[REPLAY_STATE_REGION].reuse_policy == ReusePolicy.PRIVATE
    assert regions[REPLAY_STATE_REGION].fixed_slot_count == fixed_slots
    with pytest.raises(ValueError, match="too small for live recurrent states"):
        mgr._build_cache_config(_kda_draft_record_build_config(mgr._minimum_live_gpu_quota() - 1))


@skip_no_cuda
@pytest.mark.parametrize(
    ("has_draft", "pool_ratio", "expected_attention", "expected_draft"),
    [
        pytest.param(False, [0.375, 0.625], 0.625, 0.0, id="separate-drafter"),
        pytest.param(True, [0.5, 0.375, 0.125], 0.375, 0.125, id="explicit-drafter"),
        # The draft pages are half the attention page size. Equal page counts take half the bytes.
        pytest.param(True, [0.5, 0.5], 0.4, 0.2, id="inferred-drafter"),
    ],
)
def test_v2_kda_draft_records_split_the_combined_pool_ratio(
    has_draft: bool, pool_ratio: list[float], expected_attention: float, expected_draft: float
) -> None:
    mgr = _v2_kda_draft_record_manager(kda_draft_records=True, enable_block_reuse=False)
    quota = 128 << 20
    config = mgr._build_cache_config(_kda_draft_record_build_config(quota, pool_ratio))
    if has_draft:
        mgr._draft_layer_specs = (_fp8_draft_layer_spec(2),)
        mgr.layer_offsets[2] = 2
        config.layers = [
            *config.layers,
            AttentionLayerConfig(
                layer_id=LayerId(2),
                buffers=[BufferConfig(role="key", size=128)],
                sliding_window_size=mgr.max_seq_len + mgr.tokens_per_block,
            ),
        ]
    config = mgr._lay_out_regions(config)
    runtime = RuntimeKVCacheManager(config)
    try:
        groups = runtime.get_life_cycle_pool_group_indices(GPU_LEVEL)
        ratios = _introspection.current_gpu_ratio(runtime)
        replay = runtime.get_region_group_id(REPLAY_STATE_REGION)
        recurrent = runtime.get_region_group_id(RECURRENT_STATE_REGION)
        attention = runtime.get_buffer_group_id(LayerId(1), Role.KEY)
        replay_stats = runtime.get_storage_statistics(GPU_LEVEL)[groups[replay]]
        assert replay_stats.total == mgr.region_layout.region(REPLAY_STATE_REGION).fixed_slot_count
        # The translated replay weight prices the rounded pools, including sub-grain buffers.
        assert config.initial_pool_ratio[replay] == pytest.approx(ratios[groups[replay]])
        tolerance = (2 << 20) / quota
        assert ratios[groups[attention]] == pytest.approx(expected_attention, abs=tolerance)
        assert ratios[groups[recurrent]] + ratios[groups[replay]] == pytest.approx(
            1 - expected_attention - expected_draft, abs=tolerance
        )
        if has_draft:
            draft = runtime.get_buffer_group_id(LayerId(2), Role.KEY)
            assert ratios[groups[draft]] == pytest.approx(expected_draft, abs=tolerance)
    finally:
        runtime.shutdown()


@skip_no_cuda
@pytest.mark.parametrize(
    ("enable_block_reuse", "pool_ratio"),
    [(False, None), (True, None), pytest.param(False, [0.001, 0.999], id="kda-below-live-floor")],
)
def test_v2_kda_draft_records_fixed_pool_comes_out_of_the_quota(enable_block_reuse, pool_ratio):
    """With the drafts' records in the fixed replay pool, the runtime gives that pool exactly its declared slots and
    the recurrent pool at least its live floor, and the pools together take the whole GPU quota (rounded up to whole
    2 MiB grains) with or without block reuse."""
    mgr = _v2_kda_draft_record_manager(
        kda_draft_records=True, enable_block_reuse=enable_block_reuse
    )
    runtime_manager = RuntimeKVCacheManager(
        mgr._lay_out_regions(
            mgr._build_cache_config(_kda_draft_record_build_config(128 << 20, pool_ratio))
        )
    )
    try:
        pool_bytes = runtime_manager.get_quota(GPU_LEVEL)
        pools = runtime_manager.get_life_cycle_pool_group_indices(GPU_LEVEL)
        stats = runtime_manager.get_storage_statistics(GPU_LEVEL)
        replay = stats[pools[int(runtime_manager.get_region_group_id(REPLAY_STATE_REGION))]]
        recurrent = stats[pools[int(runtime_manager.get_region_group_id(RECURRENT_STATE_REGION))]]
    finally:
        runtime_manager.shutdown()
    assert replay.total == mgr.region_layout.region(REPLAY_STATE_REGION).fixed_slot_count
    assert recurrent.total >= mgr._max_resident_sequences() + mgr._num_reserved_dummy_slots
    assert 128 << 20 <= pool_bytes < (128 << 20) + (2 << 20)


def test_v2_region_only_layers_leave_the_layer_list_alone():
    """A layer whose buffers all belong to a declared region is complete without buffers of its own. With nothing
    else empty, config preparation keeps the config and the per-layer views as they are, virtual layers past the
    model's own (such as the FP4 MLA HP ring) included; an empty layer no region covers is still dropped."""
    recurrent = Region(
        "recurrent",
        RegionLifeCycle(AllocationUnit.REQUEST, HandOff.DECLARED_POINTS),
        (RegionLayer(0, (Plane(MambaRole.SSM_STATE, 64),)),),
    )
    layers = [
        SsmLayerConfig(layer_id=LayerId(0), buffers=[]),
        AttentionLayerConfig(layer_id=LayerId(1), buffers=[BufferConfig(role="key", size=256)]),
        AttentionLayerConfig(layer_id=LayerId(2), buffers=[BufferConfig(role="hp", size=256)]),
    ]
    config = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
        layers=layers,
        commit_min_snapshot=True,
    )
    mgr = object.__new__(KVCacheManagerV2)
    mgr._region_layout = RegionLayout(regions=(recurrent,))
    mgr.pp_layers = [5, 6]
    assert mgr._remove_zero_size_buffers(config) is config
    assert mgr.pp_layers == [5, 6]

    mgr._region_layout = RegionLayout()
    mgr.num_kv_heads_per_layer, mgr.head_dim_per_layer = [0, 4, 4], [64, 64, 64]
    mgr.max_attention_window_vec = [128, 128, 128]
    mgr.pp_layers = [5, 6, 7]
    compacted = mgr._remove_zero_size_buffers(config)
    assert [int(layer.layer_id) for layer in compacted.layers] == [0, 1]
    assert mgr.pp_layers == [6, 7]


@skip_no_cuda
@pytest.mark.parametrize(
    ("mode", "rank_layers"),
    [
        (mode, rank_layers)
        for mode in ("draft_records", "replay", "no_speculation", "disagg_context")
        for rank_layers in ("kda_and_attention", "kda_only")
    ]
    + [("draft_records", "no_kda")],
)
def test_v2_kimi_k3_recurrent_region_survives_config_preparation(monkeypatch, mode, rank_layers):
    """Every Kimi K3 rank with KDA layers declares their recurrent state as the REQUIRED recurrent region, whatever the
    speculation and disaggregation mode. The KDA layers stay in the layer list as SSM layer configs without buffers of
    their own, the recurrent-state group is the region's, and the recurrent pool still gets its live floor. A rank
    without KDA layers declares no region."""
    kwargs = {}
    if mode != "no_speculation":
        kwargs.update(spec_config=MTPDecodingConfig(max_draft_len=2), kda_replay_num_spec=2)
    if mode == "draft_records":
        kwargs["kda_draft_records"] = True
    if mode == "disagg_context":
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        kwargs["is_disagg"] = True
    if rank_layers == "no_kda":
        # The second pipeline rank holds only the attention layer.
        kwargs["mapping"] = Mapping(world_size=2, rank=1, tp_size=1, pp_size=2)
    mgr = _build_v2_hybrid_with_mamba_layer(
        max_batch_size=2,
        num_mamba_layers=1 if rank_layers == "no_kda" else 2,
        num_attention_layers=0 if rank_layers == "kda_only" else 1,
        conv_state_layout="q_k_v",
        mamba_num_heads=6,
        mamba_n_groups=6,
        mamba_ssm_cache_dtype=torch.float32,
        model_manager_cls=KimiK3HybridCacheManager,
        **kwargs,
    )
    try:
        assert isinstance(mgr, KimiK3HybridCacheManager)
        config = mgr.kv_cache_manager_py_config
        region_names = [region.name for region in config.regions]
        assert len(config.layers) == mgr.num_local_layers
        if rank_layers == "no_kda":
            assert mgr.local_num_mamba_layers == 0
            assert region_names == []
            assert mgr.ssm_layer_group_id is None
            return
        has_replay = mode in ("draft_records", "replay")
        assert region_names == [
            RECURRENT_STATE_REGION,
            *([REPLAY_STATE_REGION] if has_replay else []),
        ]
        assert (mgr.replay_layer_group_id is not None) == has_replay
        (recurrent_group,) = mgr.get_region_group_ids(RECURRENT_STATE_REGION)
        assert mgr.ssm_layer_group_id == recurrent_group
        assert mgr.local_num_mamba_layers == 2
        for layer in mgr.mamba_pp_layers:
            local_layer = mgr.layer_offsets[layer]
            layer_config = config.layers[local_layer]
            assert isinstance(layer_config, SsmLayerConfig) and not layer_config.buffers
            for role in (MambaRole.SSM_STATE, MambaRole.CONV_STATE):
                assert int(mgr.impl.get_buffer_group_id(LayerId(local_layer), role)) == (
                    recurrent_group
                )
        live_floor = mgr._max_resident_sequences() + mgr._num_reserved_dummy_slots
        assert any(
            len(batch.kv_caches) == live_floor
            and all(desc.capacity == 0 for desc in batch.kv_caches)
            for batch in config.constraints
        )
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        recurrent = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[recurrent_group]]
        assert recurrent.total >= math.ceil(live_floor / mgr.kv_cache_config.max_util_for_resume)
    finally:
        mgr.shutdown()


def _build_kda_replay_manager(**kwargs):
    """A real V2 hybrid manager with two KDA layers (6 heads, K = V = 8) and replay caches for two drafts."""
    return _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=2,
        spec_config=MTPDecodingConfig(max_draft_len=2),
        conv_state_layout="q_k_v",
        mamba_num_heads=6,
        mamba_n_groups=6,
        mamba_ssm_cache_dtype=torch.float32,
        kda_replay_num_spec=2,
        **kwargs,
    )


@skip_no_cuda
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_v2_kda_replay_buffers_are_private_kvcm_buffers(manager_cls):
    """Replay caches and the accepted-draft count are PRIVATE buffers of the SSM layers: their own group and replay
    slots, a fixed pool of one slot per IndexMapper slot, counted once per replay slot rather than in the per-state-slot
    bytes, and kept out of disaggregated transfers."""
    mgr = _build_kda_replay_manager(model_manager_cls=manager_cls, max_batch_size=2)
    try:
        layout = _kda_replay_layout(2, 6, 8, 3)
        replay_group = mgr.replay_layer_group_id
        assert replay_group is not None
        assert replay_group != mgr.ssm_layer_group_id
        for layer in mgr.mamba_pp_layers:
            local_layer_id = LayerId(mgr.layer_offsets[layer])
            roles = list(layout) + (
                ["prev_num_accepted_tokens"] if layer == mgr.mamba_pp_layers[0] else []
            )
            assert list(mgr._kda_replay_region.layouts[layer]) == roles
            for role in roles:
                assert int(mgr.impl.get_buffer_group_id(local_layer_id, role)) == replay_group
        layer_bytes = sum(dtype.itemsize * math.prod(shape) for dtype, shape in layout.values())
        assert mgr._mamba_state_bytes_per_slot() == 2 * (mgr.ssm_bytes + mgr.conv_bytes)
        assert mgr._kda_replay_region.bytes_per_slot == 2 * layer_bytes + 16
        # One slot per living cache: 2 * max_batch_size with overlap + 1 CUDA-graph padding dummy.
        assert mgr._index_mapper_capacity == 2 * 2 + 1
        fixed_slots = math.ceil(
            mgr._index_mapper_capacity / mgr.kv_cache_config.max_util_for_resume
        )
        # Kimi K3 declares its recurrent state as a region of its own, ahead of the replay region.
        regions = mgr.kv_cache_manager_py_config.regions
        assert [region.name for region in regions] == (
            [RECURRENT_STATE_REGION, REPLAY_STATE_REGION]
            if manager_cls is KimiK3HybridCacheManager
            else [REPLAY_STATE_REGION]
        )
        region = regions[-1]
        assert region.fixed_slot_count == fixed_slots
        assert int(mgr.impl.get_region_group_id(REPLAY_STATE_REGION)) == replay_group
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        private_stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[replay_group]]
        assert private_stats.total == fixed_slots
        for layer_id in range(2):
            layer_cache = mgr.mamba_layer_cache(layer_id)
            for name in layout:
                assert getattr(layer_cache, name).shape[0] == private_stats.total
            assert layer_cache.prev_num_accepted_tokens.shape == (private_stats.total,)
            # The count shares a 16-byte row per replay slot.
            assert layer_cache.prev_num_accepted_tokens.stride(0) == 4
        ignored = {str(role) for role in mgr.get_disagg_ignored_roles()}
        assert set(layout) | {"prev_num_accepted_tokens"} <= ignored
        page_table = build_page_table_from_manager(mgr)
        assert not page_table.layer_groups[replay_group].pool_views

        mgr.add_dummy_requests([7], token_nums=[8], is_gen=False)
        kv_cache = mgr.kv_cache_map[7]
        assert mgr.get_state_indices([7], [False]) == [
            kv_cache.get_ssm_block_base_index(mgr.ssm_layer_group_id)
        ]
        assert mgr.get_replay_state_indices([7]) == [
            kv_cache.get_ssm_block_base_index(replay_group)
        ]
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_v2_kda_replay_resets_fresh_pages_of_generation_dummies(manager_cls):
    """A PRIVATE page holds its previous owner's bytes. Requests that start in generation, such as CUDA-graph padding
    and attention-DP dummies, get their accepted-draft count reset once; later steps keep it, and the replay slot of a
    freed request is reset again for its next owner."""
    mgr = _build_kda_replay_manager(model_manager_cls=manager_cls)
    try:
        counts = mgr._kda_replay.prev_num_accepted_tokens
        counts.fill_(13)
        requests = mgr.add_dummy_requests(
            [11, 12], token_nums=[8, 8], is_gen=True, max_num_draft_tokens=2
        )
        replay_slots = mgr.get_replay_state_indices([11, 12])
        assert len(set(replay_slots)) == 2
        assert counts[replay_slots].tolist() == [0, 0]
        untouched = [slot for slot in range(counts.shape[0]) if slot not in replay_slots]
        assert all(count == 13 for count in counts[untouched].tolist())

        counts[replay_slots[0]] = 2
        mgr._setup_state_indices(requests, num_contexts=0)
        assert int(counts[replay_slots[0]]) == 2

        mgr.free_resources(requests[0])
        mgr.add_dummy_requests([11], token_nums=[8], is_gen=True, max_num_draft_tokens=2)
        assert int(counts[mgr.get_replay_state_indices([11])[0]]) == 0
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("max_util_for_resume", [0.8, 1.0])
def test_v2_kda_replay_region_holds_every_living_cache(max_util_for_resume):
    """KDA supplies the replay region's slot count: one slot per IndexMapper slot, with the headroom resume needs
    below max_util_for_resume. Every living cache can suspend and resume while holding its replay slot."""
    mgr = _build_kda_replay_manager(max_batch_size=2, max_util_for_resume=max_util_for_resume)
    try:
        assert mgr._index_mapper_capacity == 5
        expected = math.ceil(5 / max_util_for_resume)
        assert mgr.region_layout.region(REPLAY_STATE_REGION).fixed_slot_count == expected
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[mgr.replay_layer_group_id]]
        assert stats.total == expected
        request_ids = list(range(100, 105))
        for request_id in request_ids:
            mgr.add_dummy_requests([request_id], token_nums=[8], is_gen=False)
        assert len(mgr.kv_cache_map) == 5
        caches = [mgr.kv_cache_map[request_id] for request_id in request_ids]
        for cache in caches:
            cache.suspend()
        for cache in caches:
            assert cache.resume(mgr._stream.cuda_stream)
        stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[mgr.replay_layer_group_id]]
        assert stats.total - stats.free == 5
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize(
    "manager_cls, kwargs",
    [
        (KimiK3HybridCacheManager, {}),
        (KimiK3HybridCacheManager, {"kda_draft_records": True}),
        (Glm5NextCacheManager, {}),
    ],
    ids=["kimi_k3", "kimi_k3_draft_records", "glm5_next"],
)
def test_v2_kda_replay_estimate_reserves_the_fixed_pool(manager_cls, kwargs):
    """The cost estimate costs each payload where the built manager stores it: a recurrent-state slot holds the state
    and conv planes, and the replay region's fixed pool holds the replay buffers, the drafts' records included, so the
    estimate reserves exactly that pool's bytes. The GPU quota adds those bytes as they are beside the ratio-sized
    pools, which alone are scaled by 1 / max_util_for_resume. The native replay pool holds the fixed count, and the
    recurrent pool at least the live floor."""
    from tensorrt_llm._torch.configs.glm5_next import Glm5NextTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig

    max_util_for_resume = 0.8
    mgr = _build_kda_replay_manager(
        model_manager_cls=manager_cls,
        max_batch_size=2,
        max_util_for_resume=max_util_for_resume,
        **kwargs,
    )
    try:
        region = mgr.region_layout.region(REPLAY_STATE_REGION)
        fixed_bytes = region.fixed_slot_count * region.bytes_per_slot()
        assert fixed_bytes > 0
        assert mgr._fixed_region_quota() == fixed_bytes
        # The manager's geometry: two KDA layers of 6 heads, K = V = 8, a 4-tap convolution and an fp32 SSM state.
        config = Glm5NextTextConfig(
            architectures=["Glm5NextForCausalLM"],
            num_hidden_layers=3,
            layer_types=["linear_attention", "linear_attention", "deepseek_sparse_attention"],
            kv_lora_rank=512,
            index_head_dim=128,
            dtype="bfloat16",
            linear_attn_config={"num_heads": 6, "head_dim": 8, "short_conv_kernel_size": 4},
        )
        model_config = ModelConfig(
            pretrained_config=config, quant_config=QuantConfig(mamba_ssm_cache_dtype="float32")
        )
        spec_config = MTPDecodingConfig(max_draft_len=2)
        estimate_kwargs = dict(spec_config=spec_config, kda_replay_num_spec=2, **kwargs)
        estimate = manager_cls._estimate_fixed_region_bytes(
            model_config,
            mgr.mapping,
            max_batch_size=2,
            kv_cache_config=mgr.kv_cache_config,
            **estimate_kwargs,
        )
        assert estimate == fixed_bytes
        params, local_layers, _ = _get_local_mamba_cache_layout(
            model_config, mgr.mapping, spec_config=spec_config
        )
        geometry = _resolve_base_geometry_from_source(
            params, mgr.mapping, conv_state_layout="q_k_v"
        )
        estimated_state_bytes = (
            local_layers * geometry.base_state_bytes_per_layer
            + manager_cls._extra_state_bytes_per_rank(model_config, mgr.mapping, **estimate_kwargs)
        )
        assert estimated_state_bytes == mgr._mamba_state_bytes_per_slot()
        assert mgr._mamba_state_bytes_per_slot() == 2 * (mgr.ssm_bytes + mgr.conv_bytes)
        ratio_sized_quota = mgr._get_quota_from_max_tokens(mgr.kv_cache_config.max_tokens)
        assert mgr.kv_cache_manager_py_config.cache_tiers[0].quota == (
            math.ceil(ratio_sized_quota / max_util_for_resume) + fixed_bytes
        )
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        stats = mgr.impl.get_storage_statistics(GPU_LEVEL)
        assert stats[pools[mgr.replay_layer_group_id]].total == region.fixed_slot_count
        live_floor = mgr._max_resident_sequences() + mgr._num_reserved_dummy_slots
        assert stats[pools[mgr.ssm_layer_group_id]].total >= math.ceil(
            live_floor / max_util_for_resume
        )
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_v2_kda_draft_records_retained_snapshots_leave_the_replay_pool_alone():
    """Retained recurrent snapshots take recurrent slots only. Once finished prompts have filled the recurrent pool
    with their snapshots, every resident sequence and reserved dummy still gets a recurrent slot and a replay slot of
    its own, and the replay pool keeps its declared size."""
    mgr = _build_kda_replay_manager(
        kda_draft_records=True,
        max_batch_size=2,
        enable_block_reuse=True,
        additional_snapshot_offsets_from_end=[0],
    )
    live = []
    try:
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)

        def pool_stats(group):
            return mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[group]]

        replay_slots = mgr.region_layout.region(REPLAY_STATE_REGION).fixed_slot_count
        recurrent_slots = pool_stats(mgr.ssm_layer_group_id).total
        for request_id in range(1, recurrent_slots + 1):
            request = _make_v2_conversation_request(
                request_id, [request_id] * 64, f"snapshot{request_id}"
            )
            _run_v2_hybrid_context(mgr, request)
            mgr.free_resources(request)
        recurrent = pool_stats(mgr.ssm_layer_group_id)
        assert recurrent.free < recurrent.total
        replay = pool_stats(mgr.replay_layer_group_id)
        assert (replay.total, replay.free) == (replay_slots, replay_slots)

        live_ids = list(
            range(1000, 1000 + mgr._max_resident_sequences() + mgr._num_reserved_dummy_slots)
        )
        live = mgr.add_dummy_requests(
            live_ids, token_nums=[8] * len(live_ids), is_gen=True, max_num_draft_tokens=2
        )
        assert len(live) == len(live_ids)
        assert len(set(mgr.get_state_indices(live_ids, [False] * len(live_ids)))) == len(live_ids)
        assert len(set(mgr.get_replay_state_indices(live_ids))) == len(live_ids)
        assert pool_stats(mgr.ssm_layer_group_id).total == recurrent_slots
        assert pool_stats(mgr.replay_layer_group_id).total == replay_slots
    finally:
        for request in live:
            mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_v2_kda_replay_state_is_not_committed_for_reuse(manager_cls):
    """A finished request commits its recurrent snapshot for prefix reuse but not its KDA replay state. The PRIVATE
    pool is empty once the request is freed, a request reusing the prefix matches only the recurrent snapshot, and its
    accepted-draft count starts from zero."""
    mgr = _build_kda_replay_manager(
        model_manager_cls=manager_cls,
        enable_block_reuse=True,
        additional_snapshot_offsets_from_end=[0],
    )
    source = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=list(range(64)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    reader = LlmRequest(
        request_id=2,
        max_new_tokens=1,
        input_tokens=list(range(65)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    try:
        replay_group = mgr.replay_layer_group_id
        _run_v2_hybrid_context(mgr, source, state_value=1)
        source_slot = mgr.get_replay_state_indices([1])[0]
        mgr._kda_replay.prev_num_accepted_tokens[source_slot] = 2
        for layer in mgr._kda_replay.pool_layers:
            for buffer in layer.values():
                buffer[source_slot] = 7
        mgr.free_resources(source)

        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        private_stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[replay_group]]
        assert private_stats.free == private_stats.total

        mgr.prepare_expect_snapshot_points([reader])
        assert mgr.prepare_context(reader)
        reader_cache = mgr.kv_cache_map[2]
        assert reader_cache.reuse_status[mgr.ssm_layer_group_id].complete
        assert not reader_cache.reuse_status[replay_group].complete
        batch = ScheduledRequests()
        batch.append_context_request(reader)
        mgr.prepare_resources(batch)
        assert reader.prepopulated_prompt_len == 64
        state_index = mgr.get_state_indices([2], [False])[0]
        for buffer in (*mgr.all_ssm_states, *mgr.all_conv_states):
            assert torch.all(buffer[state_index] == 1)
        assert (
            int(mgr._kda_replay.prev_num_accepted_tokens[mgr.get_replay_state_indices([2])[0]]) == 0
        )
    finally:
        for request in (source, reader):
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
def test_v2_kda_draft_records_checkpoint_continues_like_a_cold_request():
    """Kimi K3 with the drafts' records keeps the state its prefill leaves at the end of the prompt, and a request
    reusing the prompt continues from it as a request that reused nothing does from the same state.

    The source verifies rounds of drafts after its prefill, which move its live state on, and is freed with drafts
    pending. The reader matches the whole prompt through the recurrent region alone; its state and conv rows are the
    ones the source's prefill left, bit for bit, and nothing is pending. Its verify rounds give, bit for bit, the
    outputs and states of a request with other tokens whose prefill left the same rows."""
    _skip_without_k3_kda_verify()
    num_spec = 3
    mgr = _v2_kda_replay_manager_with_large_slots(
        num_spec=num_spec,
        kv_cache_config=KvCacheConfig(
            max_tokens=4096,
            enable_block_reuse=True,
            max_util_for_resume=1.0,
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=0, additional_snapshot_offsets_from_end=[0]
            ),
        ),
        kda_draft_records=True,
    )

    def make_request(request_id, tokens):
        return LlmRequest(
            request_id=request_id,
            max_new_tokens=1,
            input_tokens=tokens,
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )

    source = make_request(1, list(range(64)))
    reader = make_request(2, list(range(65)))
    cold = make_request(3, list(range(1000, 1065)))
    generator = torch.Generator(device="cuda").manual_seed(11)
    layer_weights = [
        kc.make_weights(generator, include_projection=False) for _ in mgr.all_ssm_states
    ]
    state_buffers = (*mgr.all_ssm_states, *mgr.all_conv_states)
    prefill_rows = []

    def prefill(slot):
        for buffer in mgr.all_ssm_states:
            buffer[slot] = 0.1 * torch.randn(buffer.shape[1:], generator=generator, device="cuda")
        for buffer in mgr.all_conv_states:
            buffer[slot] = torch.randn(buffer.shape[1:], generator=generator, device="cuda")
        prefill_rows.extend(buffer[slot].clone() for buffer in state_buffers)

    def prefill_like_the_source(slot):
        for buffer, row in zip(state_buffers, prefill_rows, strict=True):
            buffer[slot].copy_(row)

    def verify_rounds(request_id, accepted_per_round):
        """Seed the request's conv windows from its conv state, then verify one round per entry, each accepting that
        many drafts. Returns the rounds' outputs and the final SSM states."""
        mgr.seed_kda_replay_caches_for_disagg_gen([request_id])
        (replay_slot,) = mgr.get_replay_state_indices([request_id])
        outputs = []
        for round_idx, accepted in enumerate(accepted_per_round):
            outputs.append(_k3_verify_round(mgr, request_id, layer_weights, round_idx, num_spec))
            mgr._kda_replay.prev_num_accepted_tokens[replay_slot] = accepted
        slot = mgr._request_id_to_state_index[request_id]
        return outputs, torch.stack([ssm_states[slot] for ssm_states in mgr.all_ssm_states])

    try:
        replay_group = mgr.replay_layer_group_id
        assert replay_group not in (None, mgr.ssm_layer_group_id)
        assert int(mgr.impl.get_region_group_id(RECURRENT_STATE_REGION)) == int(
            mgr.ssm_layer_group_id
        )
        _run_v2_hybrid_context(mgr, source, fill=prefill)
        source_slot = mgr._request_id_to_state_index[1]
        verify_rounds(1, [2, 3, 1])
        assert not torch.equal(mgr.all_ssm_states[0][source_slot], prefill_rows[0])
        assert (
            int(mgr._kda_replay.prev_num_accepted_tokens[mgr.get_replay_state_indices([1])[0]]) == 1
        )
        mgr.free_resources(source)

        mgr.prepare_expect_snapshot_points([reader])
        assert mgr.prepare_context(reader)
        reader_cache = mgr.kv_cache_map[2]
        assert reader_cache.reuse_status[mgr.ssm_layer_group_id].complete
        assert not reader_cache.reuse_status[replay_group].complete
        assert mgr.resize_context(reader, num_tokens=reader.context_remaining_length)
        batch = ScheduledRequests()
        batch.append_context_request(reader)
        mgr.prepare_resources(batch)
        assert reader.prepopulated_prompt_len == 64
        reader_slot = mgr.get_state_indices([2], [False])[0]
        for buffer, expected in zip(state_buffers, prefill_rows, strict=True):
            assert torch.equal(buffer[reader_slot], expected)
        assert (
            int(mgr._kda_replay.prev_num_accepted_tokens[mgr.get_replay_state_indices([2])[0]]) == 0
        )
        reader.context_current_position = reader.prompt_len
        mgr.update_context_resources(batch)
        accepted_per_round = [2, 0, 3, 1]
        outputs, states = verify_rounds(2, accepted_per_round)
        mgr.free_resources(reader)

        _run_v2_hybrid_context(mgr, cold, fill=prefill_like_the_source)
        assert cold.prepopulated_prompt_len == 0
        expected_outputs, expected_states = verify_rounds(3, accepted_per_round)
        for round_idx, (actual, expected) in enumerate(zip(outputs, expected_outputs, strict=True)):
            assert torch.isfinite(expected).all(), f"verify round {round_idx}"
            assert torch.equal(actual, expected), f"verify round {round_idx}"
        assert torch.equal(states, expected_states)
    finally:
        for request in (source, reader, cold):
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
def test_v2_kda_replay_acceptance_and_cuda_graph():
    mgr = _build_kda_replay_manager()
    try:
        requests = [_make_v2_conversation_request(i, list(range(8)), str(i)) for i in (101, 102)]
        for req in requests:
            _run_v2_hybrid_context(mgr, req)
        state_slots = torch.tensor(mgr.get_state_indices([101, 102]), device="cuda")
        # The counts live at the requests' replay slots, which the metadata hands over.
        slots = torch.tensor(mgr.get_replay_state_indices([101, 102]), device="cuda")
        # Mark the second row as padding through the public metadata interface.
        mgr.get_state_indices([101, 102], [False, True])
        accepted = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
        metadata = SimpleNamespace(
            num_seqs=2,
            num_contexts=0,
            mamba_metadata=SimpleNamespace(replay_state_indices=slots.to(torch.int32)),
        )
        for layer_id in range(2):
            counts = mgr.mamba_layer_cache(layer_id).prev_num_accepted_tokens
            assert counts[slots].tolist() == [0, 0]
        counts[slots[1]] = 1
        # Warm up on a side stream before capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mgr.update_mamba_states(metadata, accepted, state_indices=state_slots)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mgr.update_mamba_states(metadata, accepted, state_indices=state_slots)
        accepted[0] = 2
        graph.replay()
        for layer_id in range(2):
            assert mgr.mamba_layer_cache(layer_id).prev_num_accepted_tokens[slots].tolist() == [
                1,
                1,
            ]
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
@pytest.mark.parametrize(
    "role,is_disagg", [("context", True), ("generation", True), (None, True), ("context", False)]
)
def test_v2_kda_worker_role_cache(monkeypatch, role, is_disagg, manager_cls):
    """Only a disaggregated context server drops the KDA replay and draft-verify state."""
    if role is None:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    mgr = _build_kda_replay_manager(is_disagg=is_disagg, model_manager_cls=manager_cls)
    # Kimi K3 declares its recurrent state as a region on every worker.
    recurrent_regions = [RECURRENT_STATE_REGION] if manager_cls is KimiK3HybridCacheManager else []
    try:
        req = _make_v2_conversation_request(123, list(range(8)), "role")
        _run_v2_hybrid_context(mgr, req)
        cache = mgr.mamba_layer_cache(0)
        ctx_only = is_disagg and role == "context"
        from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode

        expected_mode = KDAVerifyMode.INTERMEDIATE if ctx_only else KDAVerifyMode.FUSED_REPLAY
        assert mgr.kda_context_only == ctx_only
        assert mgr.kda_verify_mode is expected_mode
        assert cache.kda_verify_mode is expected_mode
        assert isinstance(cache, KDAReplayLayerCache) != ctx_only
        assert cache.conv.shape[1:] == (144, 3)
        assert cache.temporal.shape[1:] == (6, 8, 8)
        if ctx_only:
            assert mgr.intermediate_ssm_states is None
            assert mgr.intermediate_conv_states is None
            # A context server declares no replay buffers.
            assert mgr.replay_layer_group_id is None
            assert [
                region.name for region in mgr.kv_cache_manager_py_config.regions
            ] == recurrent_regions
            assert not mgr.get_disagg_ignored_roles() & {
                DataRole(name) for name in _KDA_REPLAY_FIELDS
            }
            mgr.update_mamba_states(
                SimpleNamespace(num_seqs=1, num_contexts=1),
                torch.ones(1, device="cuda", dtype=torch.int32),
            )
        else:
            assert mgr.replay_layer_group_id is not None
            assert [region.name for region in mgr.kv_cache_manager_py_config.regions] == [
                *recurrent_regions,
                REPLAY_STATE_REGION,
            ]
            slot = mgr.get_replay_state_indices([123])[0]
            assert cache.prev_num_accepted_tokens[slot].item() == 0
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("draft_records", [False, True], ids=["replay", "draft_records"])
def test_v2_kda_asymmetric_context_generation_transfer(monkeypatch, draft_records):
    """A context server without replay caches and a generation server with them, in a PRIVATE group of its own,
    describe the same transferable recurrent state: the recurrent region on both. The generation server seeds the
    replay caches at the request's replay slot from the conv state transferred into its state slot.

    draft_records: the generation server keeps the drafts' records, whose conv windows are fp32."""
    from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
    from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
    from tensorrt_llm._torch.disaggregation.resource.utils import get_pool_view_global_layer_ids

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    ctx = _build_kda_replay_manager(is_disagg=True)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    gen = _build_kda_replay_manager(is_disagg=True, kda_draft_records=draft_records)
    try:
        assert ctx.kda_context_only and not gen.kda_context_only
        assert (DataRole("kda_state_tok") in gen._kda_replay_region.roles) == draft_records
        for mgr in (ctx, gen):
            _run_v2_hybrid_context(mgr, _make_v2_conversation_request(101, [1, 2], "transfer"))
        assert ctx.replay_layer_group_id is None and gen.replay_layer_group_id is not None
        src_slot = ctx.get_state_indices([101])[0]
        dst_slot = gen.get_state_indices([101])[0]
        dst_replay_slot = gen.get_replay_state_indices([101])[0]
        src_table = build_page_table_from_manager(ctx)
        dst_table = build_page_table_from_manager(gen)
        src_rank = RankInfo.from_kv_cache_manager("ctx", ctx, device_id=0)
        dst_rank = RankInfo.from_kv_cache_manager("gen", gen, device_id=0)
        MambaPolicy.validate_peer_compatible(src_rank, dst_rank, src_table, dst_table)
        src_group = MambaPolicy._find_mamba_layer_group(src_table)
        dst_group = MambaPolicy._find_mamba_layer_group(dst_table)
        for mgr, table, group in ((ctx, src_table, src_group), (gen, dst_table, dst_group)):
            # The page table lists the layer groups by life cycle id.
            recurrent_group = int(mgr.impl.get_region_group_id(RECURRENT_STATE_REGION))
            assert recurrent_group == int(mgr.ssm_layer_group_id)
            assert table.layer_groups[recurrent_group] is group
            assert {pv.pool_role for pv in group.pool_views} == {MAMBA_CONV_ROLE, MAMBA_SSM_ROLE}
        # A generation slot receives each view's bytes for every layer the view covers: the conv
        # and temporal state, without the replay caches.
        assert sum(
            len(get_pool_view_global_layer_ids(view, dst_group)) * view.bytes_per_layer
            for view in dst_group.pool_views
        ) == sum(
            gen.mamba_layer_cache(i).conv[dst_slot].numel() * 2
            + gen.mamba_layer_cache(i).temporal[dst_slot].numel() * 4
            for i in range(2)
        )

        # What the transfer writes into the generation slot.
        for layer_id in range(2):
            source = ctx.mamba_layer_cache(layer_id)
            target = gen.mamba_layer_cache(layer_id)
            source.conv[src_slot].fill_(layer_id + 1)
            source.temporal[src_slot].fill_(layer_id + 2)
            target.conv[dst_slot].copy_(source.conv[src_slot])
            target.temporal[dst_slot].copy_(source.temporal[src_slot])
        gen.seed_kda_replay_caches_for_disagg_gen([101])
        for layer_id in range(2):
            source = ctx.mamba_layer_cache(layer_id)
            target = gen.mamba_layer_cache(layer_id)
            assert target.prev_num_accepted_tokens[dst_replay_slot] == 0
            for section, name in enumerate(_KDA_REPLAY_BUFFERS[:3]):
                window = getattr(target, name)
                torch.testing.assert_close(
                    window[dst_replay_slot, :, :3],
                    source.conv[src_slot, section * 48 : (section + 1) * 48].to(window.dtype),
                )
    finally:
        ctx.shutdown()
        gen.shutdown()


def _kda_cache_budget(monkeypatch, available, model, mapping, **kwargs):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: available)
    monkeypatch.setattr(
        _kda_kernels,
        "is_kda_verify_shape_supported",
        lambda head_k_dim, head_dim, conv_kernel=None: True,
    )

    def _mock_max_num_spec() -> int:
        return 7

    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", _mock_max_num_spec)
    return KimiK3HybridCacheManager.get_cache_size_per_token(model, mapping, **kwargs)


@pytest.mark.parametrize(
    "role,is_disagg,available",
    [
        ("context", True, True),
        ("generation", True, True),
        (None, True, True),
        ("context", False, True),
        ("generation", True, False),
    ],
)
@pytest.mark.parametrize("interval", [0, 32, 33, 48, 256])
def test_kda_cache_budget_accounts_for_replay_role(
    monkeypatch, role, is_disagg, available, interval
):
    """Replay buffers form a fixed pool of one slot per IndexMapper slot: a fixed cost, absent on disaggregated context
    servers, that neither grows with the tokens nor rides along with the recurrent-state snapshots."""
    if role is None:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    model = _kimi_model_config()
    spec_config = MTPDecodingConfig(max_draft_len=2)
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    kwargs = dict(
        max_batch_size=2,
        max_seq_len=128,
        tokens_per_block=32,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=True,
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=interval),
        ),
        spec_config=spec_config,
        is_disagg=is_disagg,
    )
    baseline = _kda_cache_budget(monkeypatch, False, model, mapping, **kwargs)
    result = _kda_cache_budget(monkeypatch, available, model, mapping, **kwargs)
    if available and not (is_disagg and role == "context"):
        # Two layers: three BF16 [5,32] conv windows, two BF16 and one
        # FP32 [2,32] histories and BF16 [2,8] padded beta per layer;
        # one shared count per slot, padded to 16 bytes.
        per_layer = 3 * 5 * 32 * 2 + 2 * 32 * 8 + 2 * 8 * 2
        assert result[0] == baseline[0]
        # IndexMapper slots: two leases per sequence (disaggregated, or with the overlap scheduler) plus the
        # CUDA-graph padding dummies. The fixed pool adds the headroom resume needs.
        living_caches = 2 * 2 + _get_num_cuda_graph_padding_dummy_slots(spec_config, 2)
        fixed_slots = math.ceil(living_caches / kwargs["kv_cache_config"].max_util_for_resume)
        assert result[1] - baseline[1] == fixed_slots * (2 * per_layer + 16)
    else:
        assert result == baseline


@pytest.mark.parametrize("enable_block_reuse", [False, True])
@pytest.mark.parametrize("enable_attention_dp", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("pp_partition,stage_kda_layers", [(None, [2, 0]), ([2, 2], [1, 1])])
def test_kda_cache_budget_counts_one_replay_slot_per_living_cache(
    monkeypatch, enable_block_reuse, enable_attention_dp, rank, pp_partition, stage_kda_layers
):
    model = _kimi_model_config()
    mapping = Mapping(
        world_size=2,
        rank=rank,
        tp_size=1,
        pp_size=2,
        enable_attention_dp=enable_attention_dp,
        pp_partition=pp_partition,
    )
    spec_config = MTPDecodingConfig(max_draft_len=2, draft_len_schedule={1: 2, 2: 1})
    kwargs = dict(
        max_batch_size=4,
        max_seq_len=128,
        tokens_per_block=32,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=enable_block_reuse,
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=0,
                additional_snapshot_offsets_from_start=[32, 64, 64, 256],
                additional_snapshot_offsets_from_end=[0, 32, 128],
            ),
        ),
        spec_config=spec_config,
        is_disagg=False,
    )
    baseline = _kda_cache_budget(monkeypatch, False, model, mapping, **kwargs)
    result = _kda_cache_budget(monkeypatch, True, model, mapping, **kwargs)
    # Without an explicit partition, splitting the four target layers plus
    # one MTP layer puts both KDA layers on rank 0. Partition [2,2] places one
    # KDA layer on each rank, with the MTP layer appended to rank 1.
    # Every IndexMapper slot holds one replay slot: every live sequence
    # (max_batch_size * pp_size; no extra lease with pipeline parallelism),
    # every CUDA-graph padding dummy plus one more for attention DP. Snapshots
    # carry no replay caches. The fixed pool adds the headroom resume needs.
    local_kda_layers = stage_kda_layers[rank]
    replay_bytes_per_slot = 1504 * local_kda_layers + (16 if local_kda_layers else 0)
    slots = 8 + _get_num_cuda_graph_padding_dummy_slots(spec_config, 4) + int(enable_attention_dp)
    fixed_slots = math.ceil(slots / kwargs["kv_cache_config"].max_util_for_resume)
    assert result == (baseline[0], baseline[1] + fixed_slots * replay_bytes_per_slot)


def test_v2_kda_replay_seeds_disaggregated_generation_slots():
    mgr = object.__new__(KimiK3HybridCacheManager)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr._kda_replay = KDAReplayState(2)
    mgr.local_num_mamba_layers = 2
    mgr.conv_state_shape = [6, 4]
    mgr.conv_section_dims = [2, 2, 2]
    mgr._request_id_to_state_index = {101: 1, 202: 3}
    mgr._kda_replay.prev_num_accepted_tokens = torch.full((4,), 5, dtype=torch.int32)
    mgr.all_conv_states = [
        torch.arange(4 * 6 * 4, dtype=torch.float32).reshape(4, 6, 4),
        torch.arange(4 * 6 * 4, dtype=torch.float32).reshape(4, 6, 4) + 1000,
    ]

    def dim_contiguous_conv_cache() -> torch.Tensor:
        return torch.full((2, 4, 6, 2), 7.0).transpose(-1, -2)

    replay = {}
    replay["kda_conv_q"] = dim_contiguous_conv_cache()
    replay["kda_conv_k"] = dim_contiguous_conv_cache()
    replay["kda_conv_v"] = dim_contiguous_conv_cache()
    replay["kda_k_cache"] = torch.full((2, 4, 2, 2), 7.0)
    replay["kda_g_cache"] = torch.full((2, 4, 2, 2), 7.0)
    replay["kda_v_cache"] = torch.full((2, 4, 2, 2), 7.0)
    replay["kda_beta_cache"] = torch.full((2, 4, 2, 1), 7.0)

    mgr._kda_replay.pool_layers = [
        {name: buffer[layer] for name, buffer in replay.items()} for layer in range(2)
    ]

    mgr._kda_replay._conv_states = tuple(mgr.all_conv_states)
    mgr._kda_replay._conv_section_dims = tuple(mgr.conv_section_dims)
    mgr._kda_replay._committed_window = mgr.conv_state_shape[1]
    mgr.seed_kda_replay_caches_for_disagg_gen([101, 202])

    for layer_offset, conv_state in enumerate(mgr.all_conv_states):
        for slot in (1, 3):
            for replay_buffer, start in (
                (replay["kda_conv_q"], 0),
                (replay["kda_conv_k"], 2),
                (replay["kda_conv_v"], 4),
            ):
                torch.testing.assert_close(
                    replay_buffer[layer_offset, slot, :, :4],
                    conv_state[slot, start : start + 2, :],
                )
                assert torch.count_nonzero(replay_buffer[layer_offset, slot, :, 4:]) == 0
            assert torch.count_nonzero(replay["kda_k_cache"][layer_offset, slot]) == 0
            assert torch.count_nonzero(replay["kda_g_cache"][layer_offset, slot]) == 0
            assert torch.count_nonzero(replay["kda_v_cache"][layer_offset, slot]) == 0
            assert torch.count_nonzero(replay["kda_beta_cache"][layer_offset, slot]) == 0
            assert mgr._kda_replay.prev_num_accepted_tokens[slot] == 0
    assert mgr._kda_replay.prev_num_accepted_tokens[0] == 5
    assert mgr._kda_replay.prev_num_accepted_tokens[2] == 5


_KDA_REPLAY_FIELDS = (*_KDA_REPLAY_BUFFERS, "prev_num_accepted_tokens")


def _kda_replay_seed_state(stacked: bool):
    """Two KDA layers whose state and replay buffers are per-layer views of
    one allocation each, like the KVCM pool views."""
    generator = torch.Generator().manual_seed(0)
    state = KDAReplayState(2)
    state.prev_num_accepted_tokens = torch.full((4,), 5, dtype=torch.int32, device="cuda")
    conv = torch.randn(2, 4, 6, 4, generator=generator).to("cuda", torch.bfloat16)
    state._conv_states = tuple(conv[layer] for layer in range(2))
    state._conv_section_dims = (2, 2, 2)
    state._committed_window = 4
    replay = {
        name: torch.randn(2, 4, 6, 2, generator=generator)
        .to("cuda", torch.bfloat16)
        .transpose(-1, -2)
        for name in ("kda_conv_q", "kda_conv_k", "kda_conv_v")
    }
    for name, dtype in (
        ("kda_k_cache", torch.bfloat16),
        ("kda_g_cache", torch.float32),
        ("kda_v_cache", torch.bfloat16),
    ):
        replay[name] = torch.randn(2, 4, 2, 2, generator=generator).to("cuda", dtype)
    replay["kda_beta_cache"] = torch.randn(2, 4, 2, 4, generator=generator).to(
        "cuda", torch.bfloat16
    )[..., :2]
    state.pool_layers = [
        {name: buffer[layer] for name, buffer in replay.items()} for layer in range(2)
    ]
    if stacked:
        state._stack_seed_views()
        assert state._stacked_seed_replay is not None
    return state, replay


@skip_no_cuda
def test_v2_kda_replay_seed_of_all_layers_at_once_is_bit_identical():
    per_layer, per_layer_replay = _kda_replay_seed_state(stacked=False)
    stacked, stacked_replay = _kda_replay_seed_state(stacked=True)
    slots = torch.tensor([1, 3], device="cuda")

    per_layer.seed_transferred_slots(slots)
    stacked.seed_transferred_slots(slots)

    for name, buffer in per_layer_replay.items():
        assert torch.equal(stacked_replay[name], buffer), name
    assert torch.equal(stacked.prev_num_accepted_tokens, per_layer.prev_num_accepted_tokens)
    # The seeded slots hold the committed windows, the others are untouched.
    assert torch.equal(
        stacked_replay["kda_conv_k"][1, 3, :, :4], stacked._conv_states[1][3, 2:4, :]
    )
    assert stacked.prev_num_accepted_tokens.tolist() == [5, 0, 5, 0]


_GDN_MANAGERS = pytest.mark.parametrize(
    "manager_cls",
    [Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager],
    ids=["qwen3_5", "qwen4_exp"],
)
_GDN_TRITON_HISTORY = ("old_x", "old_B", "old_dt")
_GDN_RING_HISTORY = ("k_ring", "u_ring", "g_ring")


def _build_v2_gdn_replay_manager(manager_cls=Qwen35HybridCacheManager, **kwargs):
    """A V2 Qwen3.5 or Qwen4Exp manager with GDN replay on two layers."""
    kwargs.setdefault("num_mamba_layers", 2)
    return _build_v2_hybrid_with_mamba_layer(
        spec_config=MTPDecodingConfig(max_draft_len=3),
        use_replay_state_update=True,
        conv_state_layout="q_k_v",
        model_manager_cls=manager_cls,
        **kwargs,
    )


def _force_gdn_ring_replay(monkeypatch):
    """Select the FlashInfer ring layout without its kernel's geometry gates."""
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.fla.cache_manager._use_flashinfer_ring_replay",
        lambda manager, replay_enabled: replay_enabled,
    )


def _gdn_history_names(state):
    return (
        _GDN_RING_HISTORY
        if isinstance(state, GDNFlashInferRingReplayState)
        else _GDN_TRITON_HISTORY
    )


def _gdn_replay_rows(mgr, replay_slot):
    """One replay slot's (PNAT, active buffer, ring start) and clones of its per-layer history."""
    state = mgr._speculative_state
    history = [
        getattr(state, name)[layer][replay_slot].clone()
        for name in _gdn_history_names(state)
        for layer in range(mgr.local_num_mamba_layers)
    ]
    bookkeeping = (
        int(state.prev_num_accepted_tokens[replay_slot]),
        int(state.cache_buf_idx[replay_slot]),
        int(state.cache_base[replay_slot])
        if isinstance(state, GDNFlashInferRingReplayState)
        else 0,
    )
    return bookkeeping, history


def _fill_gdn_replay_slot(mgr, replay_slot, accepted, active_buffer, value):
    state = mgr._speculative_state
    state.prev_num_accepted_tokens[replay_slot] = accepted
    state.cache_buf_idx[replay_slot] = active_buffer
    if isinstance(state, GDNFlashInferRingReplayState):
        state.cache_base[replay_slot] = 5
    for name in _gdn_history_names(state):
        for layer in range(mgr.local_num_mamba_layers):
            getattr(state, name)[layer][replay_slot].fill_(value)


def _assert_gdn_replay_slot_reset(mgr, replay_slot):
    bookkeeping, history = _gdn_replay_rows(mgr, replay_slot)
    assert bookkeeping == (0, 0, 0)
    assert all(torch.count_nonzero(rows) == 0 for rows in history)


@skip_no_cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="Mixed-precision KV requires Blackwell",
)
def test_v2_gdn_replay_manager_builds_the_cold_page_window():
    """With MTP replay each GDN layer keeps its replay history in a layer group of its own, so its
    buffers sit in two groups. The cold-page first/last-N window of the attention layer still
    builds, and points its blocks at the group attention runs the layer in."""
    provider = SimpleNamespace(
        config=SimpleNamespace(algorithm="quantization_for_cold_page"),
        mixed_precision_high_window=(1, 33),
        create_cold_page_codec=lambda cache_config, **kwargs: None,
    )
    mgr = _build_v2_gdn_replay_manager(cold_page_codec_provider=provider)
    try:
        assert mgr.replay_layer_group_id not in (None, mgr.ssm_layer_group_id)
        (attention_layer,) = mgr.mixed_precision_high_layers
        (pool_id,) = mgr.mixed_precision_high_block_deltas
        assert pool_id == mgr._get_layer_execution_group(attention_layer)
        assert mgr.mixed_precision_high_block_deltas[pool_id] is not None
    finally:
        mgr.shutdown()


@skip_no_cuda
@_GDN_MANAGERS
def test_v2_gdn_replay_history_uses_private_kvcm_buffers(manager_cls):
    """Triton GDN replay history (old_x, old_B, old_dt) and its bookkeeping are the manager's replay-state region on the
    GDN layers: a PRIVATE layer group of its own and replay slots, a fixed pool of one slot per IndexMapper slot with
    the headroom resume needs, and local to the worker in disaggregated serving. The double buffer's unused
    old_dA_cumsum is not allocated."""
    mgr = _build_v2_gdn_replay_manager(manager_cls, max_batch_size=2)
    try:
        state = mgr._speculative_state
        assert isinstance(state, GDNCachedReplayState)
        assert isinstance(mgr._replay_region, GDNReplayRegion)
        replay_group = mgr.replay_layer_group_id
        assert replay_group is not None
        assert mgr._replay_region.group_id == replay_group
        assert replay_group != mgr.ssm_layer_group_id
        # One slot per living cache: 2 * max_batch_size with overlap + 1 CUDA-graph padding dummy.
        assert mgr._index_mapper_capacity == 2 * 2 + 1
        fixed_slots = math.ceil(
            mgr._index_mapper_capacity / mgr.kv_cache_config.max_util_for_resume
        )
        (region_config,) = mgr.kv_cache_manager_py_config.regions
        assert region_config.name == REPLAY_STATE_REGION
        assert region_config.fixed_slot_count == fixed_slots
        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        private_stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[replay_group]]
        assert private_stats.total == fixed_slots
        replay_slots = state.prev_num_accepted_tokens.shape[0]
        assert replay_slots == private_stats.total
        replay = mgr.region_layout.region(REPLAY_STATE_REGION)
        assert replay.bytes_per_slot() == _replay_layout_bytes(mgr._replay_region.layouts)
        assert mgr._fixed_region_quota() == fixed_slots * replay.bytes_per_slot()

        first, second = mgr.mamba_pp_layers
        history_roles = {DataRole(f"gdn_{name}") for name in _GDN_TRITON_HISTORY}
        assert set(mgr._replay_region.layouts[first]) == history_roles | {
            DataRole("gdn_replay_meta")
        }
        assert set(mgr._replay_region.layouts[second]) == history_roles
        assert mgr.get_region_group_ids(REPLAY_STATE_REGION) == (replay_group,)
        for layer_id in mgr.mamba_pp_layers:
            local_layer = LayerId(mgr.layer_offsets[layer_id])
            assert mgr.region_layout.roles(REPLAY_STATE_REGION, local_layer) == tuple(
                mgr._replay_region.layouts[layer_id]
            )
            for role in mgr._replay_region.layouts[layer_id]:
                assert mgr.impl.get_buffer_group_id(local_layer, role) == replay_group
            layer_cache = mgr.mamba_layer_cache(layer_id)
            for name in _GDN_TRITON_HISTORY:
                assert getattr(layer_cache, name).shape[0] == replay_slots
            assert layer_cache.old_dA_cumsum is None
            assert layer_cache.k_ring is None and layer_cache.cache_base is None
        # PNAT and the active buffer share one 16-byte row per slot.
        assert state.prev_num_accepted_tokens.stride(0) == 4
        assert state.cache_buf_idx.stride(0) == 4
        assert mgr.use_gdn_cached_replay_all_layer_commit
        assert mgr.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
        assert set(mgr._replay_region.layouts[first]) <= mgr.get_disagg_ignored_roles()
        page_table = build_page_table_from_manager(mgr)
        assert not page_table.layer_groups[replay_group].pool_views

        mgr.add_dummy_requests([7], token_nums=[8], is_gen=False)
        kv_cache = mgr.kv_cache_map[7]
        assert mgr.get_replay_state_indices([7]) == [
            kv_cache.get_ssm_block_base_index(replay_group)
        ]
        assert mgr.cuda_replay_state_indices[0].item() == mgr.get_replay_state_indices([7])[0]
    finally:
        mgr.shutdown()


@skip_no_cuda
@_GDN_MANAGERS
def test_v2_gdn_private_replay_group_follows_the_layer_groups(manager_cls):
    """The replay-state region's layer group, which only its PRIVATE replay buffers use, is numbered after the layers'
    own groups, although the GDN layers come before the attention layer. The recurrent and
    attention groups keep the ids they have without replay, so the pool ids of the layers' KV addressing
    (``kv_cache_pool_mapping``, the attention metadata's ``host_kv_cache_pool_mapping``) stay {0, 1}: the Qwen4Exp
    target certifies thop_attention over those two pools only."""
    plain = _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=2, conv_state_layout="q_k_v", model_manager_cls=manager_cls
    )
    try:
        assert isinstance(plain, (Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager))
        assert plain.replay_layer_group_id is None
        plain_groups = (
            int(plain.impl.get_buffer_group_id(LayerId(0), MambaRole.SSM_STATE)),
            int(plain.impl.get_layer_group_id(LayerId(2))),
        )
        plain_pools = plain.kv_cache_pool_mapping[:, 0].tolist()
    finally:
        plain.shutdown()
    mgr = _build_v2_gdn_replay_manager(manager_cls)
    try:
        assert mgr.replay_layer_group_id is not None
        groups = (mgr.ssm_layer_group_id, int(mgr.impl.get_layer_group_id(LayerId(2))))
        assert groups == plain_groups == (0, 1)
        assert mgr.replay_layer_group_id == 2
        assert mgr.kv_cache_pool_mapping[:, 0].tolist() == plain_pools == [0, 0, 1]
    finally:
        mgr.shutdown()


@_GDN_MANAGERS
@pytest.mark.parametrize("flashinfer_ring", [False, True], ids=["triton", "ring"])
def test_gdn_replay_cache_estimate_matches_declared_buffers(
    monkeypatch, manager_cls, flashinfer_ring
):
    """The cache estimate counts the Triton history as the fixed pool of PRIVATE replay slots GDNReplayRegion declares,
    one per living cache with the resume headroom, and the FlashInfer rings as bytes of every recurrent-state slot,
    matching what the manager declares."""
    from tensorrt_llm._torch.modules.fla import cache_manager as fla_cache_manager

    params = SimpleNamespace(
        num_heads=4,
        head_dim=8,
        state_size=8,
        n_groups=1,
        dtype=torch.float16,
        mamba_ssm_cache_dtype=torch.float16,
    )
    monkeypatch.setattr(
        fla_cache_manager,
        "_get_local_mamba_cache_layout",
        lambda *args, **kwargs: (params, 2, 1),
    )
    monkeypatch.setattr(
        fla_cache_manager,
        "_flashinfer_ring_replay_reason",
        lambda layout, spec_config, replay_enabled: (flashinfer_ring, None),
    )
    if manager_cls is Qwen4ExpHybridCacheManager:
        monkeypatch.setattr(
            "tensorrt_llm._torch.modules.qwen4_exp.cache_manager._get_local_mamba_cache_layout",
            lambda *args, **kwargs: (params, 2, 1),
        )
        monkeypatch.setattr(
            "tensorrt_llm._torch.modules.qwen4_exp.cache_manager._qwen4_exp_ple_state_bytes_per_rank",
            lambda *args, **kwargs: 0,
        )
    spec_config = MTPDecodingConfig(max_draft_len=3)
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    state = (
        GDNFlashInferRingReplayState(spec_config.tokens_per_gen_step)
        if flashinfer_ring
        else GDNCachedReplayState(spec_config.tokens_per_gen_step)
    )
    layout = SimpleNamespace(
        mamba_pp_layers=(0, 1),
        ssm_state_shape=(4, 8, 8),
        n_groups_per_rank=1,
        conv_state_dtype=torch.float16,
    )
    declared = sum(
        dtype.itemsize * math.prod(shape)
        for layer_id in layout.mamba_pp_layers
        for dtype, shape in state.replay_layout(
            (layout),
            layer_id,
        ).values()
    )
    kv_cache_config = KvCacheConfig(max_util_for_resume=0.8)
    max_batch_size = 4

    def fixed_bytes(**kwargs):
        return manager_cls._estimate_fixed_region_bytes(
            None, mapping, max_batch_size=max_batch_size, kv_cache_config=kv_cache_config, **kwargs
        )

    per_slot = fla_cache_manager.estimate_gdn_replay_bytes_per_slot(
        None, mapping, shares_state_slot=False, spec_config=spec_config
    )
    coupled = manager_cls._extra_state_bytes_per_rank(None, mapping, spec_config=spec_config)
    assert (per_slot, coupled) == ((0, declared) if flashinfer_ring else (declared, 0))
    # The capacity of the IndexMapper: 2 * max_batch_size with overlap, plus one CUDA-graph padding dummy.
    num_replay_slots = math.ceil((2 * max_batch_size + 1) / kv_cache_config.max_util_for_resume)
    assert fixed_bytes(spec_config=spec_config) == (
        0 if flashinfer_ring else num_replay_slots * declared
    )
    assert fixed_bytes(spec_config=spec_config) == GDNReplayRegion.estimate_fixed_bytes(
        per_slot,
        mapping,
        max_batch_size,
        kv_cache_config.max_util_for_resume,
        spec_config=spec_config,
    )
    # Without speculation, and on a disaggregated context server, nothing is declared.
    assert fixed_bytes() == 0
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    assert fixed_bytes(spec_config=spec_config, is_disagg=True) == 0
    assert (
        fla_cache_manager.estimate_gdn_replay_bytes_per_slot(
            None, mapping, shares_state_slot=False, spec_config=spec_config, is_disagg=True
        )
        == 0
    )


@skip_no_cuda
@_GDN_MANAGERS
def test_v2_gdn_private_replay_resets_fresh_pages_of_generation_dummies(manager_cls):
    """A PRIVATE page holds its previous owner's bytes. Requests that start in generation get their GDN replay slot
    reset once; later steps keep their history, and the slot of a freed request is reset again for its next owner."""
    mgr = _build_v2_gdn_replay_manager(manager_cls)
    try:
        state = mgr._speculative_state
        num_replay_slots = state.prev_num_accepted_tokens.shape[0]
        for slot in range(num_replay_slots):
            _fill_gdn_replay_slot(mgr, slot, accepted=13, active_buffer=1, value=float("nan"))

        requests = mgr.add_dummy_requests(
            [11, 12], token_nums=[8, 8], is_gen=True, max_num_draft_tokens=3
        )
        replay_slots = mgr.get_replay_state_indices([11, 12])
        assert len(set(replay_slots)) == 2
        for slot in replay_slots:
            _assert_gdn_replay_slot_reset(mgr, slot)
        untouched = [slot for slot in range(num_replay_slots) if slot not in replay_slots]
        assert all(int(state.prev_num_accepted_tokens[slot]) == 13 for slot in untouched)

        _fill_gdn_replay_slot(mgr, replay_slots[0], accepted=3, active_buffer=1, value=2.0)
        mgr._setup_state_indices(requests, num_contexts=0)
        assert _gdn_replay_rows(mgr, replay_slots[0])[0][:2] == (3, 1)

        mgr.free_resources(requests[0])
        mgr.add_dummy_requests([11], token_nums=[8], is_gen=True, max_num_draft_tokens=3)
        _assert_gdn_replay_slot_reset(mgr, mgr.get_replay_state_indices([11])[0])
        assert _gdn_replay_rows(mgr, replay_slots[1])[0][:2] == (0, 0)
    finally:
        mgr.shutdown()


@skip_no_cuda
@_GDN_MANAGERS
def test_v2_gdn_private_replay_update_advances_replay_rows(manager_cls):
    """update_mamba_states promotes the accepted convolution windows into the generation requests' state slots and, in
    the same launch, advances PNAT and the active buffer in their PRIVATE replay rows; no other replay row changes."""
    mgr = _build_v2_gdn_replay_manager(manager_cls)
    try:
        requests = [_make_v2_conversation_request(i, list(range(8)), str(i)) for i in (101, 102)]
        for req in requests:
            _run_v2_hybrid_context(mgr, req)
        state = mgr._speculative_state
        assert mgr.replay_layer_group_id is not None
        # The conv states of all layers form one stacked view, so one launch promotes them.
        assert state._stacked_conv is not None
        state_slots = torch.tensor(
            mgr.get_state_indices([101, 102], [False, False]), dtype=torch.int32, device="cuda"
        )
        replay_slots = torch.tensor(
            mgr.get_replay_state_indices([101, 102]), dtype=torch.int32, device="cuda"
        )
        meta = state._replay_meta
        meta.fill_(-1)
        rows = replay_slots.long()
        # 13 + 4 > 16 writes a checkpoint for the first request; the second appends to its history.
        meta[rows, 0] = torch.tensor([13, 2], dtype=torch.int32, device="cuda")
        meta[rows, 1] = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
        expected_meta = meta.clone()
        expected_meta[rows, 0] = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
        expected_meta[rows, 1] = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
        intermediate = state.intermediate_conv
        intermediate.copy_(torch.randn(intermediate.shape, device="cuda").to(intermediate.dtype))
        accepted = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
        metadata = SimpleNamespace(
            num_seqs=2,
            num_contexts=0,
            mamba_metadata=SimpleNamespace(
                replay_state_indices=replay_slots, replay_active_width=4
            ),
        )

        mgr.update_mamba_states(metadata, accepted, state_indices=state_slots)

        assert torch.equal(meta, expected_meta)
        for layer, conv in enumerate(mgr.all_conv_states):
            for row, (slot, count) in enumerate(zip(state_slots.tolist(), accepted.tolist())):
                assert torch.equal(conv[slot], intermediate[layer, row, count - 1])
    finally:
        mgr.shutdown()


@skip_no_cuda
@_GDN_MANAGERS
def test_v2_gdn_replay_history_is_not_committed_for_reuse(manager_cls):
    """A finished request commits its recurrent snapshot for prefix reuse but not its GDN replay history. The PRIVATE
    pool is empty once the request is freed, a request reusing the prefix matches only the recurrent snapshot, and its
    replay bookkeeping starts from reset values."""
    mgr = _build_v2_gdn_replay_manager(
        manager_cls,
        enable_block_reuse=True,
        additional_snapshot_offsets_from_end=[0],
    )
    source = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=list(range(64)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    reader = LlmRequest(
        request_id=2,
        max_new_tokens=1,
        input_tokens=list(range(65)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    try:
        replay_group = mgr.replay_layer_group_id
        _run_v2_hybrid_context(mgr, source, state_value=1)
        source_slot = mgr.get_replay_state_indices([1])[0]
        _fill_gdn_replay_slot(mgr, source_slot, accepted=5, active_buffer=1, value=7.0)
        mgr.free_resources(source)

        pools = mgr.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
        private_stats = mgr.impl.get_storage_statistics(GPU_LEVEL)[pools[replay_group]]
        assert private_stats.free == private_stats.total

        mgr.prepare_expect_snapshot_points([reader])
        assert mgr.prepare_context(reader)
        reader_cache = mgr.kv_cache_map[2]
        assert reader_cache.reuse_status[mgr.ssm_layer_group_id].complete
        assert not reader_cache.reuse_status[replay_group].complete
        batch = ScheduledRequests()
        batch.append_context_request(reader)
        mgr.prepare_resources(batch)
        assert reader.prepopulated_prompt_len == 64
        state_index = mgr.get_state_indices([2], [False])[0]
        for buffer in (*mgr.all_ssm_states, *mgr.all_conv_states):
            assert torch.all(buffer[state_index] == 1)
        _assert_gdn_replay_slot_reset(mgr, mgr.get_replay_state_indices([2])[0])
    finally:
        for request in (source, reader):
            if request.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
@_GDN_MANAGERS
def test_v2_gdn_ring_replay_buffers_share_the_recurrent_state_slot(monkeypatch, manager_cls):
    """FlashInfer addresses its rings by the recurrent-state index, so ring replay declares the rings, PNAT, active
    buffer and ring start as buffers of the GDN layer's config: they join the recurrent-state group and slot, use the
    state index, count in every state slot, take no fixed replay pool, stay out of disaggregated transfers, and are
    reset when a generation request first gets its slot."""
    _force_gdn_ring_replay(monkeypatch)
    mgr = _build_v2_gdn_replay_manager(manager_cls)
    try:
        state = mgr._speculative_state
        assert isinstance(state, GDNFlashInferRingReplayState)
        assert mgr.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY
        assert mgr.replay_layer_group_id is None
        assert not mgr.kv_cache_manager_py_config.regions
        assert mgr._fixed_region_quota() == 0
        assert mgr.cuda_replay_state_indices is mgr.cuda_state_indices
        first = mgr.mamba_pp_layers[0]
        ring_roles = {DataRole(f"gdn_{name}") for name in _GDN_RING_HISTORY}
        assert set(mgr._replay_region.layouts[first]) == ring_roles | {DataRole("gdn_replay_meta")}
        # The rings are buffers of the recurrent layers' configs, which the manager keeps out of transfers.
        assert REPLAY_STATE_REGION not in mgr.region_layout
        assert ring_roles <= mgr.get_disagg_ignored_roles()
        for layer_id in mgr.mamba_pp_layers:
            local_layer = LayerId(mgr.layer_offsets[layer_id])
            ssm_roles = {
                buffer.role
                for buffer in mgr.kv_cache_manager_py_config.layers[int(local_layer)].buffers
            }
            for role in mgr._replay_region.layouts[layer_id]:
                assert mgr.region_layout.owner(local_layer, role) is None
                assert role in ssm_roles
                assert mgr.impl.get_buffer_group_id(local_layer, role) == mgr.ssm_layer_group_id
        # Each recurrent-state slot holds the replay buffers beside the recurrent state.
        assert mgr._mamba_state_bytes_per_slot() == mgr.local_num_mamba_layers * (
            mgr.ssm_bytes + mgr.conv_bytes
        ) + _replay_layout_bytes(mgr._replay_region.layouts)
        num_slots = mgr.all_ssm_states[0].shape[0]
        assert state.cache_base.shape[0] == num_slots
        assert state.cache_base.stride(0) == 4
        n_heads, head_dim, d_state = mgr.ssm_state_shape
        n_groups = mgr._state_layout.n_groups_per_rank
        ring_size = FLASHINFER_REPLAY_RING_SIZE
        layer_cache = mgr.mamba_layer_cache(first)
        assert layer_cache.k_ring.shape == (num_slots, n_groups, ring_size, d_state)
        assert layer_cache.u_ring.shape == (num_slots, n_heads, ring_size, head_dim)
        assert layer_cache.g_ring.shape == (num_slots, n_heads, ring_size)
        assert layer_cache.old_x is None
        assert set(mgr._replay_region.layouts[first]) <= mgr.get_disagg_ignored_roles()

        for slot in range(num_slots):
            _fill_gdn_replay_slot(mgr, slot, accepted=13, active_buffer=1, value=float("nan"))
        mgr.add_dummy_requests([5], token_nums=[8], is_gen=True, max_num_draft_tokens=3)
        replay_slot = mgr.get_replay_state_indices([5])[0]
        assert replay_slot == mgr.get_state_indices([5], [False])[0]
        _assert_gdn_replay_slot_reset(mgr, replay_slot)
    finally:
        mgr.shutdown()


_skip_no_flashinfer_ring = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_flashinfer_cached_replay_available(),
    reason="Requires SM90/SM100/SM103 and FlashInfer gated_delta_rule_mtp_ucache_flush",
)


def _v2_gdn_replay_manager_with_large_slots(
    manager_cls, flashinfer_ring, bf16_states=False, gdn_mtp_replay=False
):
    """A real V2 GDN manager with replay at K = V = 128, 16 value and 4 key heads, on 6 layers. A recurrent-state slot
    (3 MiB with fp32 states for the Triton history, bf16 states for the fused verify kernel, 3 MiB of bf16 states plus
    the rings for FlashInfer) is larger than the 2 MiB allocation grain, so the pool holds a handful of slots, fewer
    than the living caches allow, and runs out before the attention pages do. max_util_for_resume 1.0 lets resume
    admit caches until the pool is full."""
    num_gdn_layers = 6
    mamba_mask = [True] * num_gdn_layers + [False]
    attn_mask = [False] * num_gdn_layers + [True]
    return manager_cls(
        mamba_params=MambaKVCacheParams(
            state_size=128,
            conv_kernel=4,
            num_heads=16,
            n_groups=4,
            head_dim=128,
            mamba_layer_mask=mamba_mask,
            target_full_attention_layer_mask=attn_mask,
            num_mamba_layers=num_gdn_layers,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.bfloat16
            if flashinfer_ring or bf16_states
            else torch.float32,
        ),
        kv_cache_config=KvCacheConfig(
            max_tokens=4096, enable_block_reuse=False, max_util_for_resume=1.0
        ),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        layer_mask=attn_mask,
        vocab_size=1024,
        use_replay_state_update=True,
        gdn_mtp_replay=gdn_mtp_replay,
    )


def _gdn_verify_inputs(mgr, round_idx, layer_offset, tokens):
    """One request's verify inputs for one GDN layer, as the mixer hands them over: q/k/v as column slices of the conv
    output and a/b as column slices of the in_proj_ba output. They depend only on the round and the layer."""
    n_heads, head_dim, d_state = mgr.ssm_state_shape
    n_groups = mgr._state_layout.n_groups_per_rank
    generator = torch.Generator(device="cuda").manual_seed(1000 * round_idx + layer_offset)
    key_width = n_groups * d_state
    packed = torch.randn(
        tokens, 2 * key_width + n_heads * head_dim, generator=generator, device="cuda"
    ).bfloat16()
    rows = packed.view(1, tokens, -1)
    ba = torch.randn(tokens, 2 * n_heads, generator=generator, device="cuda").bfloat16()
    return dict(
        q=rows[..., :key_width].view(1, tokens, n_groups, d_state),
        k=rows[..., key_width : 2 * key_width].view(1, tokens, n_groups, d_state),
        v=rows[..., 2 * key_width :].view(1, tokens, n_heads, head_dim),
        b=ba[:, :n_heads].view(1, tokens, n_heads),
        a=ba[:, n_heads:].view(1, tokens, n_heads),
        packed=packed,
    )


def _gdn_verify_round(mgr, request_id, layer_weights, round_idx, fused_verify=False):
    """One verify of the request's four tokens on every GDN layer, as the mixer runs the replay kernel, or with
    ``fused_verify`` the fused replay and gated RMSNorm (``trtllm::gdn_verify``). Returns the outputs."""
    state_slots = torch.tensor(
        mgr.get_state_indices([request_id], [False]), dtype=torch.int32, device="cuda"
    )
    replay_slots = torch.tensor(
        mgr.get_replay_state_indices([request_id]), dtype=torch.int32, device="cuda"
    )
    metadata = mgr.get_replay_state_update_metadata()
    tokens = metadata.replay_step_width
    outputs = []
    for layer_offset, (A_log, dt_bias) in enumerate(layer_weights):
        layer_cache = mgr.mamba_layer_cache(mgr.mamba_pp_layers[layer_offset])
        inputs = _gdn_verify_inputs(mgr, round_idx, layer_offset, tokens)
        if fused_verify:
            n_heads, head_dim, _ = mgr.ssm_state_shape
            generator = torch.Generator(device="cuda").manual_seed(2000 * round_idx + layer_offset)
            z = torch.randn(
                tokens, n_heads, head_dim, generator=generator, device="cuda"
            ).bfloat16()
            norm_weight = (
                torch.rand(head_dim, generator=generator, device="cuda") + 0.5
            ).bfloat16()
            out = torch.ops.trtllm.gdn_verify(
                inputs["packed"],
                z,
                inputs["a"][0],
                inputs["b"][0],
                A_log,
                dt_bias,
                norm_weight,
                None,
                1e-6,
                layer_cache.temporal,
                state_slots,
                layer_cache.old_x,
                layer_cache.old_B,
                layer_cache.old_dt,
                layer_cache.cache_buf_idx,
                layer_cache.prev_num_accepted_tokens,
                replay_slots,
            )
        elif mgr.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY:
            rows = replay_slots.long()
            out = flashinfer_cached_replay_update(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["a"],
                inputs["b"],
                A_log,
                dt_bias,
                layer_cache.temporal,
                state_slots,
                layer_cache.k_ring,
                layer_cache.u_ring,
                layer_cache.g_ring,
                layer_cache.prev_num_accepted_tokens[rows],
                layer_cache.cache_base[rows],
                history_size=metadata.replay_history_size,
            )
        else:
            out = fused_recurrent_gated_delta_rule_cached_replay_update(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["a"],
                inputs["b"],
                layer_cache.temporal,
                state_slots,
                layer_cache.old_x,
                layer_cache.old_B,
                layer_cache.old_dt,
                None,
                layer_cache.cache_buf_idx,
                layer_cache.prev_num_accepted_tokens,
                history_size=metadata.replay_history_size,
                use_qk_l2norm_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                packed_qkv=inputs["packed"],
                replay_indices=replay_slots,
            )
        outputs.append(out.clone())
    return torch.stack(outputs)


def _advance_gdn_replay(mgr, request_id, accepted):
    """update_mamba_states' bookkeeping for one request: the ring start (ring replay), then PNAT and the active
    buffer."""
    metadata = mgr.get_replay_state_update_metadata()
    replay_slots = torch.tensor(
        mgr.get_replay_state_indices([request_id]), dtype=torch.int32, device="cuda"
    )
    if mgr.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY:
        _advance_gdn_ring_start(mgr._speculative_state.cache_base, metadata, replay_slots)
    _advance_gdn_replay_state(
        metadata, replay_slots, torch.tensor([accepted], dtype=torch.int32, device="cuda")
    )


def _run_gdn_verify_rounds(
    manager_cls,
    flashinfer_ring,
    accepted_per_round,
    suspend_after=None,
    slot_taken=False,
    fused_verify=False,
):
    """Verify rounds of one request on a V2 GDN manager, each accepting the given number of tokens. With
    ``suspend_after``, the request is suspended after that round's acceptance and resumed, its SSM slot taken and
    overwritten by another cache meanwhile when ``slot_taken``. ``fused_verify`` verifies with
    ``trtllm::gdn_verify`` on bf16 states. Returns every round's outputs and the request's final SSM states."""
    mgr = _v2_gdn_replay_manager_with_large_slots(
        manager_cls, flashinfer_ring, bf16_states=fused_verify
    )
    others = []
    request = None
    try:
        assert (mgr.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY) == flashinfer_ring
        (request,) = mgr.add_dummy_requests(
            [1], token_nums=[8], is_gen=True, max_num_draft_tokens=3
        )
        generator = torch.Generator(device="cuda").manual_seed(7)
        n_heads = mgr.ssm_state_shape[0]
        layer_weights = [
            (
                (torch.randn(n_heads, generator=generator, device="cuda") * 0.5).bfloat16().float(),
                (torch.randn(n_heads, generator=generator, device="cuda") * 0.5).bfloat16().float(),
            )
            for _ in mgr.all_ssm_states
        ]
        # The state a prefill leaves; the replay history starts empty.
        slot = mgr.get_state_indices([1], [False])[0]
        for ssm_states in mgr.all_ssm_states:
            ssm_states[slot] = 0.1 * torch.randn(
                ssm_states.shape[1:], generator=generator, device="cuda"
            )
        _assert_gdn_replay_slot_reset(mgr, mgr.get_replay_state_indices([1])[0])

        outputs = []
        for round_idx, accepted in enumerate(accepted_per_round):
            outputs.append(_gdn_verify_round(mgr, 1, layer_weights, round_idx, fused_verify))
            _advance_gdn_replay(mgr, 1, accepted)
            if round_idx == suspend_after:
                slot = mgr.get_state_indices([1], [False])[0]
                history = _gdn_replay_rows(mgr, mgr.get_replay_state_indices([1])[0])
                mgr.suspend_request(request)
                if slot_taken:
                    _take_ssm_slot(mgr, slot, others)
                    holder = others[0]
                    holder_replay_slot = (
                        slot
                        if mgr.replay_layer_group_id is None
                        else holder.get_ssm_block_base_index(mgr.replay_layer_group_id)
                    )
                    for ssm_states in mgr.all_ssm_states:
                        ssm_states[slot] = torch.randn(
                            ssm_states.shape[1:], generator=generator, device="cuda"
                        )
                    _fill_gdn_replay_slot(
                        mgr, holder_replay_slot, accepted=9, active_buffer=1, value=3.0
                    )
                assert mgr.resume_request(request)
                mgr._setup_state_indices([request], num_contexts=0)
                if slot_taken:
                    assert mgr.get_state_indices([1], [False])[0] != slot
                # The replay pages -- PRIVATE, or the recurrent-state page that holds the rings -- follow the request
                # with PNAT, the active buffer, the ring start and the history.
                resumed = _gdn_replay_rows(mgr, mgr.get_replay_state_indices([1])[0])
                assert resumed[0] == history[0]
                assert all(torch.equal(a, b) for a, b in zip(resumed[1], history[1], strict=True))
        slot = mgr.get_state_indices([1], [False])[0]
        states = torch.stack([ssm_states[slot] for ssm_states in mgr.all_ssm_states])
        torch.cuda.synchronize()
        return outputs, states
    finally:
        for cache in others:
            cache.close()
        if request is not None:
            mgr.free_resources(request)
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("slot_taken", [True, False], ids=["slot_taken", "slot_kept"])
@pytest.mark.parametrize(
    "manager_cls, flashinfer_ring, fused_verify",
    [
        (Qwen35HybridCacheManager, False, False),
        (Qwen4ExpHybridCacheManager, False, False),
        (Qwen35HybridCacheManager, True, False),
        (Qwen35HybridCacheManager, False, True),
    ],
    ids=["qwen3_5-triton", "qwen4_exp-triton", "qwen3_5-ring", "qwen3_5-fused_verify"],
)
def test_v2_gdn_replay_suspend_resume_matches_an_unsuspended_run(
    monkeypatch, manager_cls, flashinfer_ring, fused_verify, slot_taken
):
    """A request is suspended with accepted tokens in its GDN replay history and resumes; every verify gives, bit for
    bit, the outputs and leaves the states of the same request never suspended.

    Triton replay keeps the history in PRIVATE pages with their own slots, which the cached replay kernel or the fused
    verify kernel (fused_verify) reads through the manager's page-strided views; FlashInfer ring replay keeps the rings
    and their cursors in the recurrent-state page. slot_taken: while the request is suspended, new caches fill the SSM
    pool, so the V2 runtime moves its SSM page to the host tier and gives its slot to one of them, which overwrites the
    slot's state and its own replay history; the request resumes in another SSM slot. slot_kept: nothing else runs
    while it is suspended."""
    if fused_verify and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("trtllm::gdn_verify needs SM100/SM103")
    if flashinfer_ring:
        if not is_flashinfer_cached_replay_available():
            pytest.skip("FlashInfer ring replay needs FlashInfer and an SM90/SM100/SM103 GPU")
        monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
    elif get_sm_version() < 90:
        pytest.skip("the cached replay kernel's tuned path needs sm_90+")
    accepted_per_round = [2, 1, 4, 4, 3, 1, 4, 2]
    suspend_after = 3
    expected_outputs, expected_states = _run_gdn_verify_rounds(
        manager_cls, flashinfer_ring, accepted_per_round, fused_verify=fused_verify
    )
    outputs, states = _run_gdn_verify_rounds(
        manager_cls,
        flashinfer_ring,
        accepted_per_round,
        suspend_after=suspend_after,
        slot_taken=slot_taken,
        fused_verify=fused_verify,
    )
    for round_idx, (actual, expected) in enumerate(zip(outputs, expected_outputs, strict=True)):
        assert torch.equal(actual, expected), f"verify round {round_idx}"
    assert torch.equal(states, expected_states)


_skip_no_gdn_mtp_replay = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="GDN MTP replay needs SM100/SM103",
)


def _gdn_mtp_replay_rows(mgr, replay_slot):
    """One replay slot's history length and clones of its per-layer U/K/G history."""
    state = mgr._speculative_state
    history = [
        state._layer_views(name)[layer][replay_slot].clone()
        for name in ("old_x", "old_B", "old_dt")
        for layer in range(mgr.local_num_mamba_layers)
    ]
    return int(state.prev_num_accepted_tokens[replay_slot]), history


def _gdn_mtp_round(mgr, request_id, layer_params, round_idx, accepted):
    """One verify of the request on every GDN layer through the GDN MTP replay kernel, then the
    all-layer commit of ``accepted`` tokens. Returns the verify outputs."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_gdn_mtp_replay import gdn_mtp_replay
    from tensorrt_llm._torch.modules.mamba.replay_metadata import (
        REPLAY_WORK_ITEM_WIDTH,
        snapshot_gdn_mtp_replay_work_items,
    )

    state = mgr._speculative_state
    state_slots = torch.tensor(
        mgr.get_state_indices([request_id], [False]), dtype=torch.int32, device="cuda"
    )
    replay_slots = torch.tensor(
        mgr.get_replay_state_indices([request_id]), dtype=torch.int32, device="cuda"
    )
    tokens = state.replay_step_width
    n_heads, head_dim, _ = mgr.ssm_state_shape
    is_dummy = torch.zeros(1, dtype=torch.bool, device="cuda")
    work_items = torch.zeros(1, REPLAY_WORK_ITEM_WIDTH, dtype=torch.int32, device="cuda")
    snapshot_gdn_mtp_replay_work_items(
        state_slots, replay_slots, state.prev_num_accepted_tokens, work_items
    )
    outputs = []
    for layer_offset, (conv_weight, A_log, dt_bias) in enumerate(layer_params):
        layer_cache = mgr.mamba_layer_cache(mgr.mamba_pp_layers[layer_offset])
        channels = conv_weight.shape[0]
        generator = torch.Generator(device="cuda").manual_seed(1000 * round_idx + layer_offset)
        raw_x = torch.randn(1, tokens, channels, generator=generator, device="cuda").bfloat16()
        ba = torch.randn(tokens, 2 * n_heads, generator=generator, device="cuda").bfloat16()
        out = torch.empty(1, tokens, n_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        gdn_mtp_replay(
            raw_x=raw_x,
            conv_weight=conv_weight,
            conv_state=layer_cache.conv,
            b=ba[:, :n_heads],
            a=ba[:, n_heads:],
            checkpoint=layer_cache.temporal,
            state_indices=state_slots,
            is_dummy=is_dummy,
            history_u=layer_cache.old_x,
            history_k=layer_cache.old_B,
            history_G=layer_cache.old_dt,
            history_len=layer_cache.prev_num_accepted_tokens,
            A_log=A_log,
            dt_bias=dt_bias,
            output=out,
            candidate_x=layer_cache.intermediate_conv_window[:1],
            replay_indices=replay_slots,
        )
        outputs.append(out.clone())
    state.update(
        MambaAcceptanceBatch(
            attention_metadata=SimpleNamespace(
                mamba_metadata=SimpleNamespace(replay_work_items=work_items, replay_num_decodes=1)
            ),
            num_contexts=0,
            num_generations=1,
            num_accepted_tokens=torch.tensor([accepted], dtype=torch.int32, device="cuda"),
            accepted_positions=torch.tensor([accepted - 1], dtype=torch.int32, device="cuda"),
            source_state_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
            destination_state_indices=state_slots,
            is_dummy_request=is_dummy,
        ),
        replay_slots,
    )
    return torch.stack(outputs)


def _run_gdn_mtp_rounds(manager_cls, accepted_per_round, suspend_after=None, slot_taken=False):
    """GDN MTP replay rounds of one request on a V2 manager, as _run_gdn_verify_rounds. Returns
    every round's outputs and the request's final SSM and Conv states."""
    mgr = _v2_gdn_replay_manager_with_large_slots(
        manager_cls, flashinfer_ring=False, bf16_states=True, gdn_mtp_replay=True
    )
    others = []
    request = None
    try:
        assert isinstance(mgr._speculative_state, GDNMtpReplayState)
        assert (
            mgr.gdn_verify_mode is GDNVerifyMode.MTP_REPLAY
            and not mgr.use_gdn_cached_replay_all_layer_commit
        )
        (request,) = mgr.add_dummy_requests(
            [1], token_nums=[8], is_gen=True, max_num_draft_tokens=3
        )
        generator = torch.Generator(device="cuda").manual_seed(7)
        n_heads = mgr.ssm_state_shape[0]
        channels = mgr.all_conv_states[0].shape[1]
        layer_params = [
            (
                (torch.randn(channels, 4, generator=generator, device="cuda") * 0.3).bfloat16(),
                torch.log(torch.rand(n_heads, generator=generator, device="cuda") * 7 + 1),
                torch.rand(n_heads, generator=generator, device="cuda") * 2 - 1,
            )
            for _ in mgr.all_ssm_states
        ]
        # The states a prefill leaves; the replay history starts empty.
        slot = mgr.get_state_indices([1], [False])[0]
        for ssm_states, conv_states in zip(mgr.all_ssm_states, mgr.all_conv_states):
            ssm_states[slot] = 0.05 * torch.randn(
                ssm_states.shape[1:], generator=generator, device="cuda"
            )
            conv_states[slot] = 0.3 * torch.randn(
                conv_states.shape[1:], generator=generator, device="cuda"
            )
        assert (
            int(
                mgr._speculative_state.prev_num_accepted_tokens[
                    mgr.get_replay_state_indices([1])[0]
                ]
            )
            == 0
        )

        outputs = []
        for round_idx, accepted in enumerate(accepted_per_round):
            outputs.append(_gdn_mtp_round(mgr, 1, layer_params, round_idx, accepted))
            if round_idx == suspend_after:
                slot = mgr.get_state_indices([1], [False])[0]
                history = _gdn_mtp_replay_rows(mgr, mgr.get_replay_state_indices([1])[0])
                assert history[0] > 0, "suspend with accepted tokens in the history"
                mgr.suspend_request(request)
                if slot_taken:
                    _take_ssm_slot(mgr, slot, others)
                    for ssm_states, conv_states in zip(mgr.all_ssm_states, mgr.all_conv_states):
                        ssm_states[slot] = torch.randn(
                            ssm_states.shape[1:], generator=generator, device="cuda"
                        )
                        conv_states[slot] = torch.randn(
                            conv_states.shape[1:], generator=generator, device="cuda"
                        )
                assert mgr.resume_request(request)
                mgr._setup_state_indices([request], num_contexts=0)
                if slot_taken:
                    assert mgr.get_state_indices([1], [False])[0] != slot
                # The PRIVATE replay page follows the request with its length and history.
                resumed = _gdn_mtp_replay_rows(mgr, mgr.get_replay_state_indices([1])[0])
                assert resumed[0] == history[0]
                assert all(torch.equal(a, b) for a, b in zip(resumed[1], history[1], strict=True))
        slot = mgr.get_state_indices([1], [False])[0]
        states = torch.stack([ssm_states[slot] for ssm_states in mgr.all_ssm_states])
        conv = torch.stack([conv_states[slot] for conv_states in mgr.all_conv_states])
        torch.cuda.synchronize()
        return outputs, states, conv
    finally:
        for cache in others:
            cache.close()
        if request is not None:
            mgr.free_resources(request)
        mgr.shutdown()


@_skip_no_gdn_mtp_replay
@pytest.mark.parametrize("slot_taken", [True, False], ids=["slot_taken", "slot_kept"])
@pytest.mark.parametrize(
    "manager_cls",
    [Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager],
    ids=["qwen3_5", "qwen4_exp"],
)
def test_v2_gdn_mtp_replay_suspend_resume_matches_an_unsuspended_run(manager_cls, slot_taken):
    """GDN MTP replay keeps its single-buffer history in PRIVATE pages with replay slots of their
    own, read by the replay kernel and the all-layer commit through page-strided views. A request
    suspended with accepted tokens in that history resumes, with or without losing its SSM slot,
    and every later verify gives, bit for bit, the outputs and states of a run never suspended.
    The history crosses the 16-row window, so commits fold it into the checkpoint."""
    accepted_per_round = [2, 1, 4, 4, 3, 1, 4, 2, 3, 4]
    expected = _run_gdn_mtp_rounds(manager_cls, accepted_per_round)
    actual = _run_gdn_mtp_rounds(
        manager_cls, accepted_per_round, suspend_after=3, slot_taken=slot_taken
    )
    for round_idx, (got, want) in enumerate(zip(actual[0], expected[0], strict=True)):
        assert torch.equal(got, want), f"verify round {round_idx}"
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])


@skip_no_cuda
def test_gdn_mtp_layer_addressing_falls_back_to_indirect_descriptors():
    """Evenly spaced layer views give the all-layer commit one slot-major view;
    separately allocated layers give per-layer (base address, slot stride) rows."""
    from tensorrt_llm._torch.modules.fla.cache_manager import _gdn_mtp_layer_addressing

    shape = (4, 2, 8, 8)
    pool = torch.zeros(5, 3, *shape[1:], dtype=torch.bfloat16, device="cuda")
    affine_layers = tuple(pool[:, layer] for layer in range(3))
    view, descriptors = _gdn_mtp_layer_addressing(affine_layers, shape[1:], "SSM state")
    assert descriptors is None
    assert view.shape == (5, 3, *shape[1:])
    assert view.data_ptr() == pool.data_ptr() and view.stride() == pool.stride()

    # A padded slot stride that differs per layer cannot be stacked.
    separate_layers = tuple(
        torch.zeros(5, 2 + layer, 8, 8, dtype=torch.bfloat16, device="cuda")[:, :2]
        for layer in range(3)
    )
    view, descriptors = _gdn_mtp_layer_addressing(separate_layers, shape[1:], "SSM state")
    assert view is None
    assert descriptors.dtype == torch.int64 and descriptors.shape == (3, 2)
    assert descriptors.tolist() == [
        [layer.data_ptr(), layer.stride(0)] for layer in separate_layers
    ]
    with pytest.raises(RuntimeError, match="dense inner dimensions"):
        _gdn_mtp_layer_addressing((pool[:, 0, :, :, :4],), (2, 8, 4), "SSM state")


@skip_no_cuda
@pytest.mark.parametrize(
    "ssm_dtype, sm, cute_dsl, head_dim, expected",
    [
        (torch.bfloat16, 100, True, 128, GDNMtpReplayState),
        (torch.float32, 100, True, 128, GDNCachedReplayState),
        (torch.bfloat16, 90, True, 128, GDNCachedReplayState),
        (torch.bfloat16, 100, False, 128, GDNCachedReplayState),
        (torch.bfloat16, 100, True, 64, GDNCachedReplayState),
    ],
    ids=["eligible", "fp32_states", "sm90", "no_cute_dsl", "head_dim64"],
)
def test_v2_gdn_mtp_replay_is_selected_when_supported(
    monkeypatch, ssm_dtype, sm, cute_dsl, head_dim, expected
):
    """A model whose GDN layers can use GDN MTP replay gets its state when the kernels support
    the configuration and keeps the cached replay otherwise; the GDN MTP replay history is a
    PRIVATE region with replay slots of its own, local to the worker."""
    import tensorrt_llm._torch.cute_dsl_utils as cute_dsl_utils
    import tensorrt_llm._torch.modules.fla.cache_manager as gdn_cache_manager

    monkeypatch.setattr(gdn_cache_manager, "get_sm_version", lambda: sm)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", cute_dsl)
    mgr = Qwen35HybridCacheManager(
        mamba_params=MambaKVCacheParams(
            state_size=head_dim,
            conv_kernel=4,
            num_heads=16,
            n_groups=4,
            head_dim=head_dim,
            mamba_layer_mask=[True, True, False],
            target_full_attention_layer_mask=[False, False, True],
            num_mamba_layers=2,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=ssm_dtype,
        ),
        kv_cache_config=KvCacheConfig(max_tokens=4096, enable_block_reuse=False),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        spec_config=MTPDecodingConfig(max_draft_len=3),
        layer_mask=[False, False, True],
        vocab_size=1024,
        use_replay_state_update=True,
        gdn_mtp_replay=True,
    )
    try:
        state = mgr._speculative_state
        assert type(state) is expected
        expected_mode = (
            GDNVerifyMode.MTP_REPLAY
            if expected is GDNMtpReplayState
            else GDNVerifyMode.CACHED_REPLAY
        )
        assert mgr.gdn_verify_mode is expected_mode
        if expected is not GDNMtpReplayState:
            assert isinstance(state, GDNCachedReplayState)
            assert mgr.get_replay_state_update_metadata().cache_buf_idx is not None
            return
        assert not mgr.use_gdn_cached_replay_all_layer_commit
        metadata = mgr.get_replay_state_update_metadata()
        assert metadata.cache_buf_idx is None
        assert (metadata.replay_step_width, metadata.replay_history_size) == (4, 16)
        replay_group = mgr.replay_layer_group_id
        assert replay_group is not None and replay_group != mgr.ssm_layer_group_id
        layer_cache = _layer_cache_as(mgr, mgr.mamba_pp_layers[0], GDNLayerCache)
        replay_slots = layer_cache.old_x.shape[0]
        assert layer_cache.old_x.shape == (replay_slots, 20, 16, 128)
        assert layer_cache.old_B.shape == (replay_slots, 20, 4, 128)
        assert layer_cache.old_dt.shape == (replay_slots, 16, 20)
        assert layer_cache.old_dt.dtype == torch.float32
        assert layer_cache.intermediate_conv_window.shape == (2, 4, mgr.all_conv_states[0].shape[1])
        assert (
            set(mgr._replay_region.layouts[mgr.mamba_pp_layers[0]])
            <= mgr.get_disagg_ignored_roles()
        )
        # A replay slot a generation request acquires for the first time is empty.
        state.prev_num_accepted_tokens.fill_(9)
        mgr.add_dummy_requests([5], token_nums=[8], is_gen=True, max_num_draft_tokens=3)
        assert int(state.prev_num_accepted_tokens[mgr.get_replay_state_indices([5])[0]]) == 0
    finally:
        mgr.shutdown()


@_skip_no_flashinfer_ring
def test_v2_gdn_ring_replay_flashinfer_reads_kvcm_ring_views(monkeypatch):
    """FlashInfer's ring replay takes the manager's rings, which are block-strided views of the recurrent-state slots,
    and their strided cursor rows. Over steps through flushes and ring wrap-around it gives, bit for bit, the results
    of the same rings copied into standalone contiguous tensors."""
    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
    mgr = _v2_gdn_replay_manager_with_large_slots(Qwen35HybridCacheManager, flashinfer_ring=True)
    try:
        assert mgr.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY
        requests = mgr.add_dummy_requests(
            [1, 2, 3], token_nums=[8, 8, 8], is_gen=True, max_num_draft_tokens=3
        )
        state_slots = torch.tensor(
            mgr.get_state_indices([1, 2, 3], [False] * 3), dtype=torch.int32, device="cuda"
        )
        assert mgr.get_replay_state_indices([1, 2, 3]) == state_slots.tolist()
        rows = state_slots.long()
        metadata = mgr.get_replay_state_update_metadata()
        tokens, history_size = metadata.replay_step_width, metadata.replay_history_size
        n_heads = mgr.ssm_state_shape[0]
        generator = torch.Generator(device="cuda").manual_seed(11)
        layer_offsets = (0, mgr.local_num_mamba_layers - 1)
        managed, standalone = [], []
        for layer_offset in layer_offsets:
            layer_cache = mgr.mamba_layer_cache(mgr.mamba_pp_layers[layer_offset])
            layer_cache.temporal[rows] = (
                0.5
                * torch.randn(layer_cache.temporal[rows].shape, generator=generator, device="cuda")
            ).bfloat16()
            views = {
                "ssm_states": layer_cache.temporal,
                "k_ring": layer_cache.k_ring,
                "u_ring": layer_cache.u_ring,
                "g_ring": layer_cache.g_ring,
            }
            for name in ("k_ring", "u_ring", "g_ring"):
                assert not views[name].is_contiguous()
            managed.append(views)
            standalone.append({name: view.contiguous() for name, view in views.items()})
        state = mgr._speculative_state
        assert state.prev_num_accepted_tokens.stride(0) == state.cache_base.stride(0) == 4
        standalone_meta = GDNReplayStateUpdateMetadata(
            state.prev_num_accepted_tokens.contiguous(),
            state.cache_buf_idx.contiguous(),
            tokens,
            history_size,
        )
        standalone_base = state.cache_base.contiguous()
        A_log = (torch.randn(n_heads, generator=generator, device="cuda") * 0.5).bfloat16().float()
        dt_bias = (
            (torch.randn(n_heads, generator=generator, device="cuda") * 0.5).bfloat16().float()
        )
        flushes = 0
        for step in range(12):
            flushes += int((metadata.prev_num_accepted_tokens[rows] + tokens > history_size).sum())
            for index, layer_offset in enumerate(layer_offsets):
                inputs = [
                    _gdn_verify_inputs(mgr, step, 3 * layer_offset + row, tokens)
                    for row in range(len(requests))
                ]
                packed = torch.cat([x["packed"] for x in inputs])
                key_width = 2 * mgr._state_layout.n_groups_per_rank * mgr.ssm_state_shape[2]
                qkv = packed.view(len(requests), tokens, -1)
                ba = torch.cat([torch.cat([x["b"], x["a"]], -1) for x in inputs])
                outputs = []
                for views, pnat, base in (
                    (managed[index], metadata.prev_num_accepted_tokens, state.cache_base),
                    (standalone[index], standalone_meta.prev_num_accepted_tokens, standalone_base),
                ):
                    outputs.append(
                        flashinfer_cached_replay_update(
                            qkv[..., : key_width // 2].view(len(requests), tokens, -1, 128),
                            qkv[..., key_width // 2 : key_width].view(
                                len(requests), tokens, -1, 128
                            ),
                            qkv[..., key_width:].view(len(requests), tokens, n_heads, 128),
                            ba[..., n_heads:],
                            ba[..., :n_heads],
                            A_log,
                            dt_bias,
                            views["ssm_states"],
                            state_slots,
                            views["k_ring"],
                            views["u_ring"],
                            views["g_ring"],
                            pnat[rows],
                            base[rows],
                            history_size=history_size,
                        )
                    )
                assert torch.equal(outputs[0], outputs[1]), f"step {step} layer {layer_offset}"
            accepted = torch.randint(
                1,
                tokens + 1,
                (len(requests),),
                generator=generator,
                device="cuda",
                dtype=torch.int32,
            )
            _advance_gdn_ring_start(state.cache_base, metadata, state_slots)
            _advance_gdn_replay_state(metadata, state_slots, accepted)
            _advance_gdn_ring_start(standalone_base, standalone_meta, state_slots)
            _advance_gdn_replay_state(standalone_meta, state_slots, accepted)
        assert flushes >= len(requests), f"only {flushes} flushes; increase the steps"
        for views, copies in zip(managed, standalone, strict=True):
            for name, view in views.items():
                assert torch.equal(view[rows], copies[name][rows]), name
    finally:
        mgr.shutdown()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="Mixed-precision NVFP4 KV requires Blackwell",
)
def test_v2_hybrid_mixed_precision_disagg_ids_of_a_recurrent_only_rank():
    """A pipeline rank holding only recurrent layers still names model layer L as 2L."""
    mgr = _build_v2_hybrid_with_mamba_layer(
        dtype=DataType.HALF,
        kv_cache_config=_mixed_precision_kv_cache_config(),
        num_mamba_layers=2,
        num_attention_layers=0,
    )
    try:
        assert mgr.mixed_precision_high_layers == {}
        page_table = build_page_table_from_manager(mgr)
        ids = {
            layer.local_layer_id: layer.global_layer_id
            for group in page_table.layer_groups
            for layer in group.local_layers
        }
        assert ids == {0: 0, 1: 2}
    finally:
        mgr.shutdown()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="Mixed-precision NVFP4 KV requires Blackwell",
)
def test_v2_hybrid_mixed_precision_eagle3_layer_stays_plain():
    """An Eagle3 layer in the hybrid manager keeps a normal KV cache, unlike an MTP layer."""
    from tensorrt_llm.llmapi import Eagle3DecodingConfig

    mgr = _build_v2_hybrid_with_mamba_layer(
        dtype=DataType.HALF,
        kv_cache_config=_mixed_precision_kv_cache_config(),
        num_draft_layers=1,
        spec_config=Eagle3DecodingConfig(max_draft_len=1, speculative_model="draft-model"),
        pretrained_config=SimpleNamespace(num_hidden_layers=2),
    )
    try:
        # Layer 0: recurrent state, layer 1: attention, layer 2: the Eagle3 layer.
        assert mgr.draft_layer_ids == (2,)
        assert mgr.mixed_precision_high_layers == {1: 3}
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="Mixed-precision NVFP4 KV requires Blackwell",
)
def test_v2_hybrid_mixed_precision_beside_private_mamba2_replay():
    """Mixed-precision KV with MTP replay, whose PRIVATE buffers split each recurrent layer across two groups.

    The mixed-precision page tables and the disaggregated layer ids resolve groups per buffer.
    """
    from tensorrt_llm._torch.disaggregation.resource.kv_extractor import _compute_global_layer_ids

    mgr = _build_v2_mamba2_replay_manager(
        dtype=DataType.HALF,
        kv_cache_config=_mixed_precision_kv_cache_config(),
    )
    try:
        replay_group = mgr.replay_layer_group_id
        assert replay_group is not None and replay_group != mgr.ssm_layer_group_id
        with pytest.raises(RuntimeError, match="layer groups"):
            mgr.impl.get_layer_group_id(LayerId(0))
        # Layers 0 and 1: recurrent state, layer 2: attention, layer 3: its mixed-precision high layer.
        assert mgr.mixed_precision_high_layers == {2: 3}
        low_group, high_group = (group for group, _ in mgr.mixed_precision_page_table_key(2))
        assert len({low_group, high_group, mgr.ssm_layer_group_id, replay_group}) == 4

        mgr.add_dummy_requests([123], token_nums=[128], is_gen=False)
        low_pages, high_pages = mgr.get_mixed_precision_page_tables([123], 2)
        # The MTP draft tokens extend the dummy request past its 128 tokens.
        num_blocks = mgr.kv_cache_map[123].num_blocks
        assert len(low_pages[0]) == len(high_pages[0]) == num_blocks >= 4
        assert min(low_pages[0]) >= 0
        assert high_pages[0][0] >= 0 and high_pages[0][-1] >= 0
        assert isinstance(mgr.check_invalid_values_in_kv_cache(), bool)

        # Model layer L -> 2L, the mixed-precision high layer of layer L -> 2L + 1. The PRIVATE
        # group names the recurrent layers it splits once each.
        assert sorted(_compute_global_layer_ids(mgr, replay_group)) == [0, 2]
        ids = {}
        for group, layer_ids in enumerate(mgr._layer_ids_by_group):
            ids.update(zip(layer_ids, _compute_global_layer_ids(mgr, group)))
        assert ids == {0: 0, 1: 2, 2: 4, 3: 5}
    finally:
        mgr.shutdown()


class _DraftStarted(Exception):
    """Raised in place of the first step of a worker's draft pass."""


class _AttentionOnlyCache(BaseResourceManager):
    def get_max_resource_count(self) -> int:
        return 1

    def get_needed_resource_to_completion(self, request: LlmRequest) -> int:
        return 0


class _RecordingCache(_AttentionOnlyCache):
    """Logs every acceptance it is told about, beside what the test logs itself."""

    host_kv_cache_block_offsets: torch.Tensor

    def __init__(self, log: list) -> None:
        self.log = log

    def on_speculative_acceptance(
        self, acceptance: SpeculativeAcceptance, phase: SpeculativeAcceptancePhase
    ) -> None:
        self.log.append((phase, acceptance))


def _mtp_eagle_tree_worker() -> MTPEagleDynamicTreeWorker:
    spec_config = MTPDecodingConfig(
        max_draft_len=2, use_dynamic_tree=True, dynamic_tree_max_topK=2, max_total_draft_tokens=4
    )
    spec_config._max_batch_size = 4
    worker = MTPEagleDynamicTreeWorker(spec_config)
    worker._relocate_kv_eagerly = lambda *args: None
    return worker


def _dflash_worker() -> DFlashWorker:
    worker = DFlashWorker(DFlashDecodingConfig(max_draft_len=2), Mapping())
    worker._lazy_init_ctx_buffers = lambda *args: None
    worker._ctx_len = worker._ctx_base_pages = torch.zeros(4, dtype=torch.long, device="cuda")
    worker._ctx_len_host = worker._ctx_base_host = [0] * 4
    return worker


# How to build each worker, its verification step and the first step of its draft pass.
_ACCEPTANCE_WORKERS = {
    "mtp": (
        lambda: MTPWorker(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)),
        "sample_and_accept_draft_tokens",
        "update_mtp_hidden_states",
    ),
    "mtp_eagle": (
        lambda: MTPEagleWorker(MTPDecodingConfig(max_draft_len=2)),
        "sample_and_accept_draft_tokens",
        "_prepare_attn_metadata_for_spec_dec",
    ),
    "eagle3": (
        lambda: Eagle3OneModelWorker(
            Eagle3DecodingConfig(max_draft_len=2, speculative_model="draft")
        ),
        "sample_and_accept_draft_tokens",
        "_prepare_attn_metadata_for_spec_dec",
    ),
    "mtp_eagle_tree": (
        _mtp_eagle_tree_worker,
        "sample_and_accept_draft_tokens",
        "_prepare_attn_metadata_for_spec_dec",
    ),
    "dflash": (
        _dflash_worker,
        "sample_and_accept_draft_tokens",
        "_prepare_attn_metadata_for_dflash",
    ),
    "sa": (
        lambda: SAWorker(SADecodingConfig(max_draft_len=2)),
        "_sample_and_accept_draft_tokens",
        "_generate_draft_tokens",
    ),
}
_LINEAR_ACCEPTANCE_WORKERS = [kind for kind in _ACCEPTANCE_WORKERS if kind != "mtp_eagle_tree"]


def _acceptance_worker(
    kind: str,
    num_accepted_tokens: torch.Tensor,
    at_draft_start: Callable[[], None] | None = None,
) -> SpecWorkerBase:
    """A real worker whose verification accepts the given token counts and whose draft pass stops at its first step,
    after at_draft_start has looked at what the worker did before it."""
    build, verification, draft_start = _ACCEPTANCE_WORKERS[kind]
    worker = build()
    accepted_tokens = torch.zeros(len(num_accepted_tokens), 3, dtype=torch.int32, device="cuda")
    setattr(worker, verification, lambda *args: (accepted_tokens, num_accepted_tokens))

    def start_draft(*args: object, **kwargs: object) -> None:
        if at_draft_start is not None:
            at_draft_start()
        raise _DraftStarted

    setattr(worker, draft_start, start_draft)
    return worker


def _run_acceptance(
    worker: SpecWorkerBase,
    manager: BaseResourceManager | None,
    num_seqs: int,
    num_contexts: int,
    state_slots: list[int] | None = None,
    runtime_draft_len: int = 2,
) -> dict[str, torch.Tensor]:
    """Run the worker's forward on a batch of num_seqs requests, context requests first."""
    mamba_metadata = None
    if state_slots is not None:
        mamba_metadata = SimpleNamespace(
            state_indices=torch.tensor(state_slots, dtype=torch.int32, device="cuda")
        )
    attn_metadata = SimpleNamespace(
        num_seqs=num_seqs,
        num_contexts=num_contexts,
        kv_cache_manager=manager,
        mamba_metadata=mamba_metadata,
        _seq_lens_cuda=None,
        all_rank_num_tokens=None,
        force_prepare_spec_dec_tree_mask=False,
    )
    spec_metadata = SimpleNamespace(
        runtime_draft_len=runtime_draft_len,
        spec_resource_manager=None,
        is_cuda_graph=False,
        request_ids=None,
        batch_indices_cuda=None,
    )
    logits = torch.zeros(num_seqs, 8, device="cuda")
    return worker._forward_impl(None, None, None, logits, attn_metadata, spec_metadata, None)


_ACCEPTANCE_MANAGERS = pytest.mark.parametrize(
    "manager_cls",
    [NemotronHybridCacheManager, Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager],
)


def _build_acceptance_manager(
    manager_cls: type[MambaHybridCacheManagerV2], num_seqs: int
) -> MambaHybridCacheManagerV2:
    """A real V2 hybrid manager with empty state slots and a distinct verification state per request and step."""
    mgr = _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=2,
        spec_config=MTPDecodingConfig(max_draft_len=4),
        conv_state_layout="x_b_c" if manager_cls is NemotronHybridCacheManager else "q_k_v",
        model_manager_cls=manager_cls,
    )
    state = mgr._speculative_state
    for written in (state.intermediate_ssm, state.intermediate_conv):
        written.copy_(torch.randn(written.shape, device="cuda").to(written.dtype))
    for pool in (*mgr.all_ssm_states, *mgr.all_conv_states):
        pool.zero_()
    mgr._refresh_dummy_request_mask([False] * num_seqs)
    return mgr


def _assert_state_slots(
    mgr: MambaHybridCacheManagerV2, kept: dict[int, tuple[int, int]], empty: Iterable[int]
) -> None:
    """kept maps a state slot to the (generation request, step) whose verification state it holds."""
    state = mgr._speculative_state
    for pools, written in (
        (mgr.all_ssm_states, state.intermediate_ssm),
        (mgr.all_conv_states, state.intermediate_conv),
    ):
        for layer, pool in enumerate(pools):
            for slot, (request, step) in kept.items():
                assert torch.equal(pool[slot], written[layer, request, step])
            for slot in empty:
                assert not pool[slot].any()


@skip_no_cuda
@pytest.mark.parametrize("kind", _LINEAR_ACCEPTANCE_WORKERS)
@_ACCEPTANCE_MANAGERS
def test_worker_acceptance_keeps_the_accepted_state_before_drafting(
    kind: str, manager_cls: type[MambaHybridCacheManagerV2]
) -> None:
    """When a worker starts drafting, each generation request's state slot holds the state written for its last accepted
    token and the context request's slot is as it was."""
    mgr = _build_acceptance_manager(manager_cls, num_seqs=3)
    try:
        # A context request, then generation requests accepting one and two draft tokens.
        accepted = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")
        worker = _acceptance_worker(
            kind,
            accepted,
            at_draft_start=lambda: _assert_state_slots(
                mgr, kept={1: (0, 1), 2: (1, 2)}, empty=[0, 3]
            ),
        )
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, mgr, num_seqs=3, num_contexts=1, state_slots=[3, 1, 2])
    finally:
        mgr.shutdown()


@skip_no_cuda
@_ACCEPTANCE_MANAGERS
def test_dynamic_tree_acceptance_keeps_the_accepted_leaf_state(
    manager_cls: type[MambaHybridCacheManagerV2],
) -> None:
    """A dynamic-tree step keeps the state at the deepest accepted tree node, not at the count."""
    mgr = _build_acceptance_manager(manager_cls, num_seqs=3)
    try:
        # The first generation request accepts tree nodes 1 and 3, the second only the golden token.
        accepted = torch.tensor([1, 3, 1], dtype=torch.int32, device="cuda")
        worker = _acceptance_worker(
            "mtp_eagle_tree",
            accepted,
            at_draft_start=lambda: _assert_state_slots(
                mgr, kept={1: (0, 4), 2: (1, 0)}, empty=[0, 3]
            ),
        )
        worker._accepted_draft_indices_tensor[1] = torch.tensor([1, 3], dtype=torch.int32)
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, mgr, num_seqs=3, num_contexts=1, state_slots=[3, 1, 2])
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("kind", list(_ACCEPTANCE_WORKERS))
def test_context_only_acceptance_keeps_the_state_slots(kind: str) -> None:
    """A batch of context requests has no state to keep. Before drafting only MTPWorker raises anything, its auxiliary
    phase, and the state slots stay empty."""
    mgr = _build_acceptance_manager(NemotronHybridCacheManager, num_seqs=2)
    try:
        mgr.on_speculative_acceptance = raised = MagicMock(wraps=mgr.on_speculative_acceptance)
        before_drafting = []
        worker = _acceptance_worker(
            kind,
            torch.ones(2, dtype=torch.int32, device="cuda"),
            at_draft_start=lambda: before_drafting.extend(
                call.args[1] for call in raised.call_args_list
            ),
        )
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, mgr, num_seqs=2, num_contexts=2, state_slots=[3, 1])
        assert before_drafting == (
            [SpeculativeAcceptancePhase.AUXILIARY_STATE] if kind == "mtp" else []
        )
        _assert_state_slots(mgr, kept={}, empty=range(4))
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("kind", _LINEAR_ACCEPTANCE_WORKERS)
def test_step_without_drafting_keeps_the_state_slots(kind: str) -> None:
    """A step whose draft length is zero samples one target token per request, drafts nothing, raises no acceptance
    and leaves the state slots as they were."""
    mgr = _build_acceptance_manager(NemotronHybridCacheManager, num_seqs=2)
    try:
        mgr.on_speculative_acceptance = raised = MagicMock(wraps=mgr.on_speculative_acceptance)
        worker = _acceptance_worker(kind, torch.tensor([2, 3], dtype=torch.int32, device="cuda"))
        target_tokens = torch.tensor([5, 7], dtype=torch.int32, device="cuda")
        worker._sample_tokens_for_batch = lambda *args: target_tokens
        result = _run_acceptance(
            worker, mgr, num_seqs=2, num_contexts=0, state_slots=[3, 1], runtime_draft_len=0
        )
        assert result["new_tokens"].tolist() == [[5], [7]]
        assert result["next_draft_tokens"].shape == (2, 0)
        raised.assert_not_called()
        _assert_state_slots(mgr, kept={}, empty=range(4))
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_step_without_drafting_commits_only_generation_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cache that verifies single tokens keeps step zero for each generation row."""
    mgr = _build_acceptance_manager(NemotronHybridCacheManager, num_seqs=3)
    try:
        monkeypatch.setattr(type(mgr), "commits_every_generation_step", True)
        worker = _acceptance_worker("mtp", torch.ones(3, dtype=torch.int32, device="cuda"))
        target_tokens = torch.tensor([5, 6, 7], dtype=torch.int32, device="cuda")
        worker._sample_tokens_for_batch = lambda *args: target_tokens
        _run_acceptance(
            worker, mgr, num_seqs=3, num_contexts=1, state_slots=[3, 2, 1], runtime_draft_len=0
        )
        _assert_state_slots(mgr, kept={2: (0, 0), 1: (1, 0)}, empty=[0, 3])
    finally:
        mgr.shutdown()


@skip_no_cuda
@pytest.mark.parametrize("kind", list(_ACCEPTANCE_WORKERS))
@pytest.mark.parametrize("manager", [None, _AttentionOnlyCache()], ids=["no_cache", "attention"])
def test_acceptance_without_recurrent_state_goes_on_to_draft(
    kind: str, manager: BaseResourceManager | None
) -> None:
    worker = _acceptance_worker(kind, torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda"))
    # Only the dynamic-tree worker resolves leaf positions, and only for a cache that keeps recurrent state.
    worker._accepted_leaf_intermediate_positions = resolve_leaf = MagicMock()
    with pytest.raises(_DraftStarted):
        _run_acceptance(worker, manager, num_seqs=3, num_contexts=1)
    resolve_leaf.assert_not_called()


@skip_no_cuda
@pytest.mark.parametrize(
    "kind, phases",
    [
        (
            "mtp",
            [SpeculativeAcceptancePhase.BASE_STATE, SpeculativeAcceptancePhase.AUXILIARY_STATE],
        ),
        ("mtp_eagle", [SpeculativeAcceptancePhase.BASE_STATE]),
        ("eagle3", [SpeculativeAcceptancePhase.BASE_STATE]),
        ("mtp_eagle_tree", [SpeculativeAcceptancePhase.BASE_STATE]),
        ("dflash", [SpeculativeAcceptancePhase.BASE_STATE]),
        ("sa", [SpeculativeAcceptancePhase.BASE_STATE]),
    ],
)
def test_worker_reports_the_acceptance_to_the_cache_before_drafting(
    kind: str, phases: list[SpeculativeAcceptancePhase]
) -> None:
    """Before it drafts, a worker tells the cache the accepted counts of the whole batch and how the batch splits into
    context and generation requests. Only MTPWorker has the auxiliary state committed that early."""
    log, reported = [], []
    accepted = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")
    worker = _acceptance_worker(kind, accepted, at_draft_start=lambda: reported.extend(log))
    with pytest.raises(_DraftStarted):
        _run_acceptance(worker, _RecordingCache(log), num_seqs=3, num_contexts=1)
    assert [phase for phase, _ in reported] == phases
    for _, acceptance in reported:
        assert acceptance.num_accepted_tokens is accepted
        assert (acceptance.num_contexts, acceptance.num_gens) == (1, 2)


class _LoggedEvent(torch.cuda.Event):
    """A CUDA event that logs when it is recorded and when a stream is made to wait for it."""

    log: list

    def record(self, stream: torch.cuda.Stream | None = None) -> None:
        self.log.append("recorded")
        super().record(stream)

    def wait(self, stream: torch.cuda.Stream | None = None) -> None:
        self.log.append("joined")
        super().wait(stream)


@skip_no_cuda
def test_mtp_eagle_commits_the_base_state_on_its_stream_and_joins_it_before_the_auxiliary_state() -> (
    None
):
    """In a multi-stream step, a worker with a commit stream has the base state committed on that stream, beside its
    draft pass. The step waits for that commit before the auxiliary state and ends with the accepted state kept."""
    mgr = _build_acceptance_manager(Qwen35HybridCacheManager, num_seqs=2)
    try:
        log = []
        worker = _acceptance_worker(
            "mtp_eagle", torch.tensor([2, 3], dtype=torch.int32, device="cuda")
        )
        worker._promotion_stream = torch.cuda.Stream()
        worker._promotion_done = _LoggedEvent()
        worker._promotion_done.log = log
        commit = mgr.on_speculative_acceptance

        def logged_commit(
            acceptance: SpeculativeAcceptance, phase: SpeculativeAcceptancePhase
        ) -> None:
            log.append((phase, torch.cuda.current_stream() == worker._promotion_stream))
            commit(acceptance, phase)

        mgr.on_speculative_acceptance = logged_commit
        # The draft pass over the target's own KV cache is one call, so the step runs to its end.
        worker._uses_external_shared_target_kv = True
        worker._forward_external_shared_target_kv_draft_loop = lambda **kwargs: log.append("draft")
        worker._prepare_next_new_tokens = lambda *args: None
        with with_multi_stream(True):
            _run_acceptance(worker, mgr, num_seqs=2, num_contexts=0, state_slots=[3, 1])

        assert log == [
            (SpeculativeAcceptancePhase.BASE_STATE, True),
            "recorded",
            "draft",
            "joined",
            (SpeculativeAcceptancePhase.AUXILIARY_STATE, False),
        ]
        _assert_state_slots(mgr, kept={3: (0, 1), 1: (1, 2)}, empty=[0, 2])
    finally:
        mgr.shutdown()


def _log_handler_commit(log: list) -> SimpleNamespace:
    """A handler as models register on a worker, logging the commit it is asked for."""
    return SimpleNamespace(commit_speculative_states=lambda *args: log.append(("handler", args)))


@skip_no_cuda
def test_mtp_commits_registered_handlers_then_the_cache_before_drafting() -> None:
    log, committed = [], []
    accepted = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    worker = _acceptance_worker("mtp", accepted, at_draft_start=lambda: committed.extend(log))
    worker.register_auxiliary_state_handler(_log_handler_commit(log))
    with pytest.raises(_DraftStarted):
        _run_acceptance(
            worker, _RecordingCache(log), num_seqs=2, num_contexts=0, state_slots=[3, 1]
        )
    assert [entry[0] for entry in committed] == [
        SpeculativeAcceptancePhase.BASE_STATE,
        "handler",
        SpeculativeAcceptancePhase.AUXILIARY_STATE,
    ]
    handler_accepted, handler_slots, handler_num_contexts = committed[1][1]
    assert handler_accepted is accepted
    assert handler_slots.tolist() == [3, 1] and handler_num_contexts == 0


@skip_no_cuda
def test_mtp_eagle_commits_registered_handlers_then_the_cache_after_drafting() -> None:
    log = []
    accepted = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    worker = _acceptance_worker("mtp_eagle", accepted)
    worker.register_auxiliary_state_handler(_log_handler_commit(log))
    # The draft pass over the target's own KV cache is one call, so the step runs to its end.
    worker._uses_external_shared_target_kv = True
    worker._forward_external_shared_target_kv_draft_loop = lambda **kwargs: log.append(("draft",))
    worker._prepare_next_new_tokens = lambda *args: None
    _run_acceptance(worker, _RecordingCache(log), num_seqs=2, num_contexts=0, state_slots=[3, 1])
    assert [entry[0] for entry in log] == [
        SpeculativeAcceptancePhase.BASE_STATE,
        "draft",
        "handler",
        SpeculativeAcceptancePhase.AUXILIARY_STATE,
    ]


def _separate_draft_cache_metadata(
    target: BaseResourceManager, num_seqs: int, num_contexts: int
) -> Mock:
    """A TRTLLM metadata stand-in over the target manager that keeps the real bookkeeping of the draft-manager swap."""
    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.kv_cache_manager = target
    metadata.num_seqs, metadata.num_contexts = num_seqs, num_contexts
    metadata._seq_lens_cuda = metadata.all_rank_num_tokens = None
    metadata.enable_flash_mla = metadata.locality_domain_enabled = False
    metadata.spec_decoding_packed_mask = metadata.spec_decoding_position_offsets = None
    metadata.spec_decoding_generation_lengths = None
    metadata.draft_kv_cache_block_offsets = torch.zeros(1, dtype=torch.int32)
    metadata.prepare_for_draft_forward.return_value = None
    metadata.draft_replay_swapped_attrs = {}
    for helper in ("record_draft_swap", "swap_for_draft", "restore_draft_swaps"):
        setattr(metadata, helper, partial(getattr(TrtllmAttentionMetadata, helper), metadata))
    return metadata


@skip_no_cuda
def test_mtp_eagle_raises_both_phases_on_the_target_beside_a_separate_draft_cache() -> None:
    """With a separate draft KV cache the draft pass runs with the draft manager swapped into the metadata. Both phases
    reach the target manager, with the batch split of the target forward; the draft manager is told nothing."""
    target_log, draft_log = [], []
    target, draft = _RecordingCache(target_log), _RecordingCache(draft_log)
    draft.host_kv_cache_block_offsets = torch.zeros(1, dtype=torch.int32)
    accepted = torch.tensor([4, 2, 3], dtype=torch.int32, device="cuda")
    accepted_tokens = torch.zeros(3, 3, dtype=torch.int32, device="cuda")
    worker = MTPEagleWorker(MTPDecodingConfig(max_draft_len=2), use_separate_draft_kv_cache=True)
    worker.sample_and_accept_draft_tokens = lambda *args: (accepted_tokens, accepted)
    worker.prepare_1st_drafter_inputs = lambda **kwargs: {}
    worker._prepare_next_new_tokens = lambda *args: None
    during_draft = []

    def draft_loop(
        inputs: object,
        attn_metadata: Mock,
        spec_metadata: SimpleNamespace,
        draft_model: object,
        draft_kv_cache_manager: BaseResourceManager,
        *args: object,
    ) -> tuple[None, None]:
        # The worker's draft loop without its draft forwards: the cache swap, and the rewritten batch split.
        with worker.draft_kv_cache_context(
            attn_metadata, draft_kv_cache_manager, enable_draft_locality_domain_forkjoin=True
        ) as draft_metadata:
            during_draft.append(draft_metadata.kv_cache_manager)
            draft_metadata.num_contexts = 0
        return None, None

    worker._forward_draft_loop = draft_loop
    attn_metadata = _separate_draft_cache_metadata(target, num_seqs=3, num_contexts=1)
    spec_metadata = SimpleNamespace(
        runtime_draft_len=2,
        spec_resource_manager=None,
        is_cuda_graph=False,
        request_ids=None,
        batch_indices_cuda=None,
    )
    resource_manager = ResourceManager(
        {
            ResourceManagerType.KV_CACHE_MANAGER: target,
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft,
        }
    )
    worker._forward_impl(
        None,
        torch.zeros(1, 3, dtype=torch.int32, device="cuda"),
        None,
        torch.zeros(3, 8, device="cuda"),
        attn_metadata,
        spec_metadata,
        None,
        resource_manager=resource_manager,
    )

    assert during_draft == [draft] and attn_metadata.kv_cache_manager is target
    assert not draft_log
    assert [
        (phase, acceptance.num_contexts, acceptance.num_gens) for phase, acceptance in target_log
    ] == [
        (SpeculativeAcceptancePhase.BASE_STATE, 1, 2),
        (SpeculativeAcceptancePhase.AUXILIARY_STATE, 1, 2),
    ]


def _build_ple_acceptance_manager(
    spec_config: MTPDecodingConfig | Eagle3DecodingConfig,
) -> Qwen4ExpHybridCacheManager:
    """A real Qwen4-Exp manager of a one-model layout whose first layer keeps PLE state."""
    return _build_v2_hybrid_with_mamba_layer(
        num_mamba_layers=2,
        num_draft_layers=1,
        spec_config=spec_config,
        conv_state_layout="q_k_v",
        model_manager_cls=Qwen4ExpHybridCacheManager,
        pretrained_config=SimpleNamespace(
            ple_layer_ids=[1],
            num_hidden_layers=3,
            hc_count=1,
            hidden_size=4,
            ple_conv_kernel_size=2,
            ngram_size=3,
            torch_dtype=torch.float32,
        ),
    )


def _stage_ple_candidates(mgr: Qwen4ExpHybridCacheManager, slots: list[int]) -> list[torch.Tensor]:
    """Leave on the manager what the PLE layer's verification leaves: per generation request, the state after each of
    three proposed tokens, a value of its own for each. Returns the candidates of the two PLE pools."""
    slots = torch.tensor(slots, device="cuda")
    record = mgr.ple_speculative_record(0)
    staged = []
    for pool, field in zip(mgr.ple_layer_cache(0), ("conv_states", "ngram_contexts")):
        pool.zero_()
        values = torch.arange(1, len(slots) * 3 + 1, device="cuda").to(pool.dtype)
        candidates = values.view(len(slots), 3, *[1] * (pool.dim() - 1))
        candidates = candidates.expand(-1, -1, *pool.shape[1:]).contiguous()
        setattr(record, field, (pool, slots, candidates))
        staged.append(candidates)
    return staged


def _assert_ple_slots(
    mgr: Qwen4ExpHybridCacheManager,
    staged: list[torch.Tensor],
    kept: dict[int, tuple[int, int]],
    empty: Iterable[int],
) -> None:
    """kept maps a state slot to the (generation request, proposed token) whose PLE state it holds."""
    for pool, candidates in zip(mgr.ple_layer_cache(0), staged):
        for slot, (request, token) in kept.items():
            assert torch.equal(pool[slot], candidates[request, token])
        for slot in empty:
            assert not pool[slot].any()


_PLE_SLOTS = [3, 1]


def _ple_layer_verification(
    mgr: Qwen4ExpHybridCacheManager,
) -> tuple[Callable[[Qwen4ExpHybridCacheManager], None], torch.Tensor, torch.Tensor]:
    """A model's PLE layer and the tokens and values it verifies: three tokens for each of two requests.

    Returns the verification forward, which takes the pools and the record from the manager it is given, and the
    tokens and values.
    """
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel
    from tensorrt_llm._torch.modules.qwen4_exp.ple import PLEMetadata, Qwen4ExpPLE

    conv_pool, context_pool = mgr.ple_layer_cache(0)
    channels, state_len = conv_pool.shape[1:]
    ple = object.__new__(Qwen4ExpPLE)
    torch.nn.Module.__init__(ple)
    ple.conv_channels, ple.short_conv_state_len = channels, state_len
    ple.conv_state_shape, ple.ngram_context_len = (channels, state_len), context_pool.shape[1]
    # A kernel of two taps: the state is one dilation long.
    ple.short_conv_dilation = state_len
    ple.conv1d = torch.nn.Conv1d(
        channels, channels, 2, groups=channels, dilation=state_len, bias=False, device="cuda"
    )
    model = object.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(model)

    tokens = torch.arange(100, 106, device="cuda")
    values = torch.randn(6, channels, device="cuda")
    metadata = PLEMetadata.build(
        tokens,
        torch.tensor([3, 3], device="cuda"),
        torch.tensor(_PLE_SLOTS, device="cuda"),
        is_decode=False,
        eos_token_id=0,
        use_spec_decoding=True,
        host_seq_lens=[3, 3],
    )

    def verify(manager: Qwen4ExpHybridCacheManager) -> None:
        conv_state, ngram_context, record = model._resolve_ple_pools(
            SimpleNamespace(kv_cache_manager=manager), ple, 0, 2, torch.device("cuda")
        )
        with torch.no_grad():
            ple._short_conv(values, metadata, conv_state, record)
        combined = torch.cat((ngram_context[metadata.state_indices], metadata.padded_tokens), dim=1)
        ple._commit_ngram_context(combined, metadata, ngram_context, record)

    return verify, tokens, values


def _fill_ple_pools(mgr: Qwen4ExpHybridCacheManager) -> tuple[torch.Tensor, torch.Tensor]:
    """Give every slot of the two PLE pools a state of its own. Returns a copy of the pools."""
    conv_pool, context_pool = mgr.ple_layer_cache(0)
    conv_pool.copy_(torch.randn(conv_pool.shape, device="cuda"))
    context_pool.copy_(torch.randint(1, 100, context_pool.shape, device="cuda"))
    return conv_pool.clone(), context_pool.clone()


def _assert_ple_prefix_state(
    mgr: Qwen4ExpHybridCacheManager,
    initial: tuple[torch.Tensor, torch.Tensor],
    tokens: torch.Tensor,
    values: torch.Tensor,
    accepted: list[int],
) -> None:
    """Each request's slot holds the PLE state after the tokens it accepted; the other slots are as they were."""
    conv_pool, context_pool = mgr.ple_layer_cache(0)
    initial_conv, initial_context = initial
    state_len, context_len = conv_pool.shape[2], context_pool.shape[1]
    for row, (slot, keep) in enumerate(zip(_PLE_SLOTS, accepted)):
        row_tokens = slice(3 * row, 3 * row + 3)
        conv_history = torch.cat((initial_conv[slot], values[row_tokens].T), dim=1)
        torch.testing.assert_close(conv_pool[slot], conv_history[:, keep : keep + state_len])
        token_history = torch.cat((initial_context[slot], tokens[row_tokens]))
        assert torch.equal(context_pool[slot], token_history[keep : keep + context_len])
    for slot in (0, 2):
        assert torch.equal(conv_pool[slot], initial_conv[slot])
        assert torch.equal(context_pool[slot], initial_context[slot])


@skip_no_cuda
def test_ple_layer_verification_then_mtp_acceptance_keeps_the_accepted_prefix_state() -> None:
    """The PLE layer verifies three tokens per request on the pools the model resolves from the manager. When MTPWorker
    starts drafting, each request's slot holds the PLE state after the tokens it accepted."""
    mgr = _build_ple_acceptance_manager(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True))
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        initial = _fill_ple_pools(mgr)
        verify, tokens, values = _ple_layer_verification(mgr)
        verify(mgr)

        accepted = [2, 3]
        worker = _acceptance_worker(
            "mtp",
            torch.tensor(accepted, dtype=torch.int32).cuda(),
            at_draft_start=lambda: _assert_ple_prefix_state(mgr, initial, tokens, values, accepted),
        )
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, mgr, num_seqs=2, num_contexts=0, state_slots=_PLE_SLOTS)
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_acceptance_keeps_the_ple_state_on_a_rebuilt_manager() -> None:
    """A model outlives a cache manager: one is built to size the memory and dropped. A verification after the rebuild
    leaves its candidates with the new manager, whose acceptance keeps the accepted prefix state in its pools."""
    spec_config = MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)
    first = _build_ple_acceptance_manager(spec_config)
    try:
        first._refresh_dummy_request_mask([False] * 2)
        verify, tokens, values = _ple_layer_verification(first)
        verify(first)
    finally:
        first.shutdown()

    second = _build_ple_acceptance_manager(spec_config)
    try:
        second._refresh_dummy_request_mask([False] * 2)
        initial = _fill_ple_pools(second)
        verify(second)

        accepted = [3, 1]
        worker = _acceptance_worker(
            "mtp",
            torch.tensor(accepted, dtype=torch.int32).cuda(),
            at_draft_start=lambda: _assert_ple_prefix_state(
                second, initial, tokens, values, accepted
            ),
        )
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, second, num_seqs=2, num_contexts=0, state_slots=_PLE_SLOTS)
    finally:
        second.shutdown()


@skip_no_cuda
def test_verification_and_acceptance_replay_in_a_cuda_graph() -> None:
    """One CUDA graph captures a verification forward, a target layer's QSA snapshot and the acceptance after them.
    Replayed with other accepted counts and other side-cache pages, it keeps the PLE state of the tokens accepted then
    and restores the QSA entries of those rejected, on the pages of that replay."""
    mgr = _build_ple_acceptance_manager(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True))
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        initial = _fill_ple_pools(mgr)
        verify, tokens, values = _ple_layer_verification(mgr)
        worker = MTPWorker(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True))
        attn_metadata = SimpleNamespace(kv_cache_manager=mgr)
        accepted = torch.zeros(2, dtype=torch.int32, device="cuda")

        # A target layer's indexer sees the same three tokens per request. Each request has one side-cache page.
        indexer = object.__new__(QSAIndexer)
        torch.nn.Module.__init__(indexer)
        qsa_metadata = SimpleNamespace(
            num_contexts=0,
            num_seqs=2,
            num_tokens=6,
            num_ctx_tokens=0,
            is_cuda_graph=True,
            seq_lens_cuda=torch.tensor([3, 3], dtype=torch.int32, device="cuda"),
            kv_cache_manager=mgr,
        )
        requests = torch.arange(2, device="cuda").repeat_interleave(3)
        within = torch.arange(3, device="cuda").repeat(2)
        request_pages = torch.zeros(2, dtype=torch.long, device="cuda")
        before = torch.arange(1, 25, dtype=torch.float32, device="cuda").reshape(4, 3, 1, 2)
        index_cache = before.clone()
        written = torch.full((6, 1, 2), -1.0, device="cuda")
        # The layer does not own the request-wide positions.
        no_positions = torch.empty(0, device="cuda")

        def step() -> None:
            verify(mgr)
            pages = request_pages[requests]
            indexer._capture_speculative_cache_state(
                layer_idx=2,
                request_indices=requests,
                pages=pages,
                within=within,
                index_cache=index_cache,
                position_cache=no_positions,
                metadata=qsa_metadata,
            )
            index_cache[pages, within] = written
            worker._commit_accepted_auxiliary_state(
                SpeculativeAcceptance(attn_metadata, accepted, num_contexts=0, num_gens=2)
            )

        def start(counts: list[int], pages: list[int]) -> None:
            for pool, state in zip(mgr.ple_layer_cache(0), initial):
                pool.copy_(state)
            index_cache.copy_(before)
            accepted.copy_(torch.tensor(counts, dtype=torch.int32))
            request_pages.copy_(torch.tensor(pages))

        def assert_kept(counts: list[int], pages: list[int]) -> None:
            _assert_ple_prefix_state(mgr, initial, tokens, values, counts)
            expected = before.clone()
            for count, page in zip(counts, pages):
                expected[page, :count] = -1
            assert torch.equal(index_cache, expected)

        start([2, 3], [0, 1])
        step()
        assert_kept([2, 3], [0, 1])

        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            step()
        for counts, pages in (([3, 1], [2, 3]), ([1, 2], [3, 0])):
            start(counts, pages)
            graph.replay()
            torch.cuda.synchronize()
            assert_kept(counts, pages)
    finally:
        mgr.shutdown()


def _run_whole_step(
    worker: SpecWorkerBase, mgr: Qwen4ExpHybridCacheManager, draft_loop: Callable[..., object]
) -> None:
    """Run a step of two generation requests to its end, the draft pass being one call over the target's KV cache."""
    worker._uses_external_shared_target_kv = True
    worker._forward_external_shared_target_kv_draft_loop = draft_loop
    worker._prepare_next_new_tokens = lambda *args: None
    _run_acceptance(worker, mgr, num_seqs=2, num_contexts=0, state_slots=[3, 1])


@skip_no_cuda
def test_mtp_eagle_acceptance_keeps_the_accepted_ple_state_after_drafting() -> None:
    """MTPEagleWorker has the PLE state committed once its draft pass is over, not before."""
    mgr = _build_ple_acceptance_manager(MTPDecodingConfig(max_draft_len=2))
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        staged = _stage_ple_candidates(mgr, slots=[3, 1])
        worker = _acceptance_worker("mtp_eagle", torch.tensor([2, 3], dtype=torch.int32).cuda())
        during_draft = []
        _run_whole_step(
            worker,
            mgr,
            lambda **kwargs: during_draft.extend(pool.clone() for pool in mgr.ple_layer_cache(0)),
        )
        assert len(during_draft) == 2 and not any(pool.any() for pool in during_draft)
        _assert_ple_slots(mgr, staged, kept={3: (0, 1), 1: (1, 2)}, empty=[0, 2])
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_eagle3_acceptance_leaves_the_ple_state_as_verification_wrote_it() -> None:
    """Qwen4-Exp keeps the accepted PLE state under one-model MTP only. Under Eagle3 the PLE layer has no record to
    leave candidates on, and a step that accepts fewer tokens leaves the state after all three verified tokens."""
    mgr = _build_ple_acceptance_manager(
        Eagle3DecodingConfig(max_draft_len=2, speculative_model="draft")
    )
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        initial = _fill_ple_pools(mgr)
        verify, tokens, values = _ple_layer_verification(mgr)
        verify(mgr)
        assert mgr.ple_speculative_record(0) is None
        worker = _acceptance_worker("eagle3", torch.tensor([2, 1], dtype=torch.int32).cuda())
        _run_whole_step(worker, mgr, lambda **kwargs: None)
        _assert_ple_prefix_state(mgr, initial, tokens, values, accepted=[3, 3])
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_mtp_eagle_tree_step_stages_no_ple_or_qsa_state() -> None:
    """MTPEagleDynamicTreeWorker raises no auxiliary phase, so the manager hands the PLE layer no record and lets no
    QSA layer take a snapshot. A step that accepts only the golden token leaves the state after all three verified
    tokens."""
    mgr = _build_ple_acceptance_manager(
        MTPDecodingConfig(
            max_draft_len=2,
            use_dynamic_tree=True,
            dynamic_tree_max_topK=2,
            max_total_draft_tokens=4,
        )
    )
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        initial = _fill_ple_pools(mgr)
        verify, tokens, values = _ple_layer_verification(mgr)
        verify(mgr)
        assert mgr.ple_speculative_record(0) is None
        assert not mgr.commits_qsa_speculative_record(2)
        worker = _acceptance_worker("mtp_eagle_tree", torch.ones(2, dtype=torch.int32).cuda())
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, mgr, num_seqs=2, num_contexts=0, state_slots=_PLE_SLOTS)
        _assert_ple_prefix_state(mgr, initial, tokens, values, accepted=[3, 3])
    finally:
        mgr.shutdown()


def _hold_qsa_record(mgr: Qwen4ExpHybridCacheManager, layer_idx: int) -> torch.Tensor:
    """Leave on the manager what a layer's QSA indexer leaves: the index entries of the first request's four
    verification tokens as they were before the forward wrote them. Returns a view of the entries, now written."""
    index_cache = torch.zeros(1, 4, 1, 2, device="cuda")
    pages = torch.zeros(4, dtype=torch.long, device="cuda")
    within = torch.arange(4, device="cuda")
    mgr.hold_qsa_speculative_record(
        layer_idx,
        QSASpeculativeRecord(
            request_indices=torch.zeros(4, dtype=torch.long, device="cuda"),
            token_ordinals=within,
            pages=pages,
            within=within,
            index_values=index_cache[pages, within].clone(),
            index_cache=index_cache,
        ),
    )
    index_cache.fill_(1)
    return index_cache[0, :, 0, 0]


@skip_no_cuda
def test_mtp_acceptance_restores_the_qsa_entries_of_rejected_tokens_in_target_layers() -> None:
    """The first request accepts two of its four verification tokens: a target layer gets the entries of the other two
    back. The manager has only the target's layers hold a record."""
    mgr = _build_ple_acceptance_manager(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True))
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        _stage_ple_candidates(mgr, slots=[3, 1])
        # The model has three layers; the layer after them is the draft's.
        assert mgr.commits_qsa_speculative_record(2) and not mgr.commits_qsa_speculative_record(3)
        target_entries = _hold_qsa_record(mgr, layer_idx=2)

        def assert_committed() -> None:
            assert target_entries.tolist() == [1, 1, 0, 0]
            assert not mgr._qsa_speculative_records

        worker = _acceptance_worker(
            "mtp", torch.tensor([2, 3], dtype=torch.int32).cuda(), at_draft_start=assert_committed
        )
        with pytest.raises(_DraftStarted):
            _run_acceptance(worker, mgr, num_seqs=2, num_contexts=0, state_slots=[3, 1])
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_eagle3_acceptance_leaves_the_qsa_entries_as_verification_wrote_them() -> None:
    mgr = _build_ple_acceptance_manager(
        Eagle3DecodingConfig(max_draft_len=2, speculative_model="draft")
    )
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        assert not mgr.commits_qsa_speculative_record(2)
        target_entries = _hold_qsa_record(mgr, layer_idx=2)
        worker = _acceptance_worker("eagle3", torch.tensor([2, 3], dtype=torch.int32).cuda())
        _run_whole_step(worker, mgr, lambda **kwargs: None)
        assert target_entries.tolist() == [1, 1, 1, 1]
    finally:
        mgr.shutdown()


@skip_no_cuda
def test_acceptance_that_fails_leaves_no_qsa_record_on_the_manager() -> None:
    """A target layer's restore raises after another layer's has finished: that layer keeps its restored entries and
    the manager holds neither record."""
    mgr = _build_ple_acceptance_manager(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True))
    try:
        mgr._refresh_dummy_request_mask([False] * 2)
        _stage_ple_candidates(mgr, slots=[3, 1])
        restored_entries = _hold_qsa_record(mgr, layer_idx=1)
        _hold_qsa_record(mgr, layer_idx=2)
        # One entry short of the layer's four tokens.
        failing = mgr._qsa_speculative_records[2]
        failing.index_values = failing.index_values[:3]
        worker = _acceptance_worker("mtp", torch.tensor([2, 3], dtype=torch.int32).cuda())
        with pytest.raises(RuntimeError, match="must match"):
            _run_acceptance(worker, mgr, num_seqs=2, num_contexts=0, state_slots=[3, 1])
        assert restored_entries.tolist() == [1, 1, 0, 0]
        assert not mgr._qsa_speculative_records
    finally:
        mgr.shutdown()


def test_v2_update_resources_reconciles_shrunk_caches_on_partial_failure_and_exception(
    monkeypatch: pytest.MonkeyPatch,
):
    """Batched resize_many notifies _after_shrink for every cache that shrank before raising."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm2_mod

    class _FakeImpl:
        def __init__(self, resize_many_fn):
            self.resize_many = resize_many_fn

    monkeypatch.setattr(kvcm2_mod, "KVCacheManagerPy", _FakeImpl)
    monkeypatch.setattr(
        kvcm2_mod, "_update_kv_cache_draft_token_location", lambda *args, **kwargs: None
    )

    class _FakeCache:
        def __init__(self, cap: int):
            self.capacity = cap
            self.is_active = True

    def _make_mgr_and_batch(resize_many_fn):
        mgr = object.__new__(KVCacheManagerV2)
        mgr.kv_cache_type = CacheTypeCpp.SELF
        mgr.impl = _FakeImpl(resize_many_fn)
        c0, c1 = _FakeCache(10), _FakeCache(10)
        mgr.kv_cache_map = {1: c0, 2: c1}
        mgr._inflight_draft_lens = {}
        mgr._allocated_draft_lens = {1: 2, 2: 2}
        mgr._keep_growth_block = False
        mgr.kv_compression_manages_history = False
        mgr.is_draft = False
        mgr._kv_reserve_draft_tokens = 0
        shrunk: list[int] = []
        committed: list[int] = []
        mgr._sharing = SimpleNamespace(_on_shrink=lambda req_id, _c: shrunk.append(req_id))
        mgr._generation_history_length = lambda req: 8
        mgr.try_commit_generation_blocks = lambda req: committed.append(req.py_request_id)

        def _req(rid: int):
            return SimpleNamespace(
                py_request_id=rid,
                state=LlmRequestState.GENERATION_IN_PROGRESS,
                is_attention_dp_dummy=False,
                py_num_accepted_draft_tokens=0,
                py_rewind_len=2,
            )

        batch = ScheduledRequests()
        batch.generation_requests = [_req(1), _req(2)]
        return mgr, batch, shrunk, committed

    # Case 1: resize_many returns [False, True] -> req 2 still gets _after_shrink and commit.
    def _partial_fail(caches, caps, hists):
        caches[1].capacity = caps[1]
        return [False, True]

    mgr, batch, shrunk, committed = _make_mgr_and_batch(_partial_fail)
    with pytest.raises(ValueError, match="request 1"):
        mgr.update_resources(batch)
    assert shrunk == [2]
    assert committed == [2]
    assert 2 not in mgr._allocated_draft_lens

    # Case 2: resize_many shrinks req 1 then raises -> req 1 still gets _after_shrink.
    def _mid_batch_throw(caches, caps, hists):
        caches[0].capacity = caps[0]
        raise RuntimeError("boom")

    mgr2, batch2, shrunk2, _ = _make_mgr_and_batch(_mid_batch_throw)
    with pytest.raises(RuntimeError, match="boom"):
        mgr2.update_resources(batch2)
    assert shrunk2 == [1]

    # Case 3: try_commit_generation_blocks raises on req 1 -> both req 1 and req 2
    # already had _after_shrink and _allocated_draft_lens.pop applied.
    def _all_ok(caches, caps, hists):
        for cache, cap in zip(caches, caps):
            cache.capacity = cap
        return [True, True]

    mgr3, batch3, shrunk3, _ = _make_mgr_and_batch(_all_ok)

    def _failing_commit(req):
        if req.py_request_id == 1:
            raise RuntimeError("commit out of pages")

    mgr3.try_commit_generation_blocks = _failing_commit
    with pytest.raises(RuntimeError, match="commit out of pages"):
        mgr3.update_resources(batch3)
    assert shrunk3 == [1, 2]
    assert not mgr3._allocated_draft_lens
