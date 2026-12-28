# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.backends.sparse.hooks import get_sparse_attention_hooks
from tensorrt_llm._torch.attention.backends.sparse.qsa import (
    QSAAttentionMetadata,
    QSASparseMetadataParams,
    QSASparseParams,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.module import QSASparseHooks
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager
from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager, get_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    QSASparseAttentionConfig,
    SkipSoftmaxAttentionConfig,
)
from tensorrt_llm.mapping import Mapping


def _sparse_params() -> QSASparseParams:
    return QSASparseParams(
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        token_topk=2048,
        compress_ratio=4,
    )


def test_qsa_config_is_exported_from_llmapi() -> None:
    from tensorrt_llm.llmapi import QSASparseAttentionConfig as PublicQSAConfig

    assert PublicQSAConfig is QSASparseAttentionConfig


def test_qsa_config_uses_checkpoint_geometry_without_mutating_user_config() -> None:
    checkpoint_config = SimpleNamespace(
        indexer_n_heads=6,
        indexer_kv_heads=1,
        indexer_head_dim=96,
        indexer_budget=1024,
        indexer_compress_ratio=8,
    )

    sparse_config = QSASparseAttentionConfig()
    initial_config = sparse_config.model_dump()
    params = sparse_config.to_sparse_params(pretrained_config=checkpoint_config)

    assert params == QSASparseParams(
        index_n_heads=6,
        index_kv_heads=1,
        index_head_dim=96,
        token_topk=1024,
        compress_ratio=8,
        seq_len_threshold=1024,
    )
    assert sparse_config.seq_len_threshold is None
    assert sparse_config.model_dump() == initial_config


def test_qsa_config_forwards_heuristic_topk_opt_in() -> None:
    """The GVR opt-in is a serving knob, not checkpoint geometry."""
    checkpoint_config = SimpleNamespace(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )

    params = QSASparseAttentionConfig(enable_heuristic_topk=True).to_sparse_params(
        pretrained_config=checkpoint_config
    )

    assert params.enable_heuristic_topk is True
    assert params.block_topk == 512
    assert (
        QSASparseAttentionConfig()
        .to_sparse_params(pretrained_config=checkpoint_config)
        .enable_heuristic_topk
        is False
    )


def test_qsa_config_resolves_mtp_index_share_from_user_then_checkpoint() -> None:
    """The draft-loop reuse is a serving knob the checkpoint can also default."""
    base = dict(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    plain = SimpleNamespace(**base)
    from_checkpoint = SimpleNamespace(**base, index_share_for_mtp_iteration=True)

    assert not QSASparseAttentionConfig().to_sparse_params(pretrained_config=plain).mtp_index_share
    assert (
        QSASparseAttentionConfig()
        .to_sparse_params(pretrained_config=from_checkpoint)
        .mtp_index_share
    )
    # An explicit user value wins over the checkpoint default in both directions.
    assert (
        QSASparseAttentionConfig(index_share_for_mtp_iteration=True)
        .to_sparse_params(pretrained_config=plain)
        .mtp_index_share
    )
    assert (
        not QSASparseAttentionConfig(index_share_for_mtp_iteration=False)
        .to_sparse_params(pretrained_config=from_checkpoint)
        .mtp_index_share
    )


def test_qsa_config_rejects_missing_checkpoint_geometry() -> None:
    with pytest.raises(ValueError, match="indexer_budget"):
        QSASparseAttentionConfig().to_sparse_params(pretrained_config=SimpleNamespace())


@pytest.mark.parametrize(
    "field",
    ("index_n_heads", "index_kv_heads", "index_head_dim", "token_topk", "compress_ratio"),
)
def test_qsa_config_rejects_checkpoint_geometry_overrides(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        QSASparseAttentionConfig(**{field: 1})


def test_qsa_config_preserves_explicit_dense_threshold() -> None:
    sparse_config = QSASparseAttentionConfig(seq_len_threshold=16384)
    params = sparse_config.to_sparse_params(
        pretrained_config=SimpleNamespace(
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )
    )

    assert sparse_config.seq_len_threshold == 16384
    assert params.seq_len_threshold == 16384
    assert params.dense_seq_len_threshold == 16384


def test_qsa_config_resolves_geometry_once_for_runtime_consumers() -> None:
    checkpoint_config = SimpleNamespace(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=1024,
        indexer_compress_ratio=4,
    )
    sparse_config = QSASparseAttentionConfig()
    resolved = sparse_config._resolve_checkpoint_defaults(checkpoint_config)

    assert sparse_config.seq_len_threshold is None
    assert resolved.seq_len_threshold == 1024
    assert resolved.to_sparse_params() == sparse_config.to_sparse_params(
        pretrained_config=checkpoint_config
    )


def test_model_config_resolves_qsa_geometry_before_graph_and_cache_setup() -> None:
    checkpoint_config = SimpleNamespace(
        indexer_n_heads=6,
        indexer_kv_heads=1,
        indexer_head_dim=96,
        indexer_budget=4096,
        indexer_compress_ratio=8,
    )

    model_config = ModelConfig(
        pretrained_config=checkpoint_config,
        sparse_attention_config=QSASparseAttentionConfig(),
    )

    assert model_config.sparse_attention_config == (
        QSASparseAttentionConfig()._resolve_checkpoint_defaults(checkpoint_config)
    )


def test_qsa_sparse_hook_is_registered() -> None:
    attention = SimpleNamespace(sparse_params=_sparse_params())

    hooks = get_sparse_attention_hooks(attention)

    assert isinstance(hooks, QSASparseHooks)


def test_qsa_empty_batch_keeps_the_regular_backend_path() -> None:
    metadata = object.__new__(QSAAttentionMetadata)
    metadata._num_tokens = 0

    output = QSASparseHooks().forward(
        attention=SimpleNamespace(),
        q=torch.empty((0,)),
        k=None,
        v=None,
        attn_metadata=metadata,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_window_size=None,
        attention_mask_data=None,
        mrope_config=None,
        attention_sinks=None,
        relative_attention_bias=None,
        relative_attention_max_distance=0,
        has_lora=False,
        output_gate=None,
    )

    assert output is None


def test_qsa_metadata_allows_a_pp_rank_without_local_sparse_layers(monkeypatch) -> None:
    monkeypatch.setattr(TrtllmAttentionMetadata, "__post_init__", lambda self: None)
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.qsa_position_layer_id = None
    metadata = object.__new__(QSAAttentionMetadata)
    metadata.kv_cache_manager = manager
    metadata.sparse_metadata_params = QSASparseMetadataParams(
        token_topk=2048,
        compress_ratio=4,
    )

    metadata.__post_init__()

    assert not metadata.qsa_has_local_layers


def test_qsa_hybrid_routes_to_sparse_v2_cache_manager(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import _util

    # The model declares another manager, so only the QSA route selects the sparse one.
    monkeypatch.setattr(
        _util, "resolve_recurrent_kv_cache_manager_cls", lambda config: MambaHybridCacheManagerV2
    )
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"]),
        sparse_attention_config=QSASparseAttentionConfig(),
        get_num_mamba_layers=lambda: 1,
        # Real ModelConfig declares both with defaults; the helix x
        # speculation manager check reads them.
        mapping=None,
        spec_config=None,
    )
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True)

    manager_cls = get_kv_cache_manager_cls(model_config, kv_cache_config)

    assert manager_cls is Qwen4ExpHybridCacheManager


def test_qsa_hybrid_rejects_kv_cache_manager_v1() -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"]),
        sparse_attention_config=QSASparseAttentionConfig(),
        get_num_mamba_layers=lambda: 1,
        # Real ModelConfig declares both with defaults; the helix x
        # speculation manager check reads them.
        mapping=None,
        spec_config=None,
    )

    with pytest.raises(ValueError, match="requires use_kv_cache_manager_v2=True"):
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(use_kv_cache_manager_v2=False),
        )


@pytest.mark.parametrize("use_v2", [True, False])
def test_qsa_rejects_non_hybrid_models(use_v2: bool) -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(),
        sparse_attention_config=QSASparseAttentionConfig(),
    )

    with pytest.raises(ValueError, match="requires a hybrid"):
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(use_kv_cache_manager_v2=use_v2),
        )


def test_qsa_rejects_zero_recurrent_layer_hybrid_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.setattr(_util, "declares_recurrent_state", lambda config: True)
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"]),
        sparse_attention_config=QSASparseAttentionConfig(),
        get_num_mamba_layers=lambda: 0,
        mapping=None,
        spec_config=None,
    )

    with pytest.raises(ValueError, match="at least one recurrent layer"):
        get_kv_cache_manager_cls(model_config, KvCacheConfig(use_kv_cache_manager_v2=True))


@pytest.mark.parametrize(
    "sparse_config",
    [None, QSASparseAttentionConfig(), SkipSoftmaxAttentionConfig(threshold_scale_factor=1.0)],
)
def test_qwen4_cache_manager_uses_only_qsa_index_geometry(
    monkeypatch,
    sparse_config,
) -> None:
    checkpoint_config = SimpleNamespace(
        architectures=["Qwen4ExpForCausalLM"],
        vocab_size=151936,
        hidden_size=2560,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        num_hidden_layers=2,
        torch_dtype=torch.bfloat16,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=128,
        linear_conv_kernel_dim=4,
        linear_num_value_heads=16,
        linear_num_key_heads=16,
        linear_value_head_dim=128,
        ple_layer_ids=[1],
        ple_conv_kernel_size=2,
        ngram_size=3,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=96,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, *args, **kwargs: None)
    # The built model names the fewest chunk tokens before an in-forward snapshot point.
    model = torch.nn.Module()
    model.inforward_snapshot_min_main = 65
    model_engine = SimpleNamespace(
        model=model,
        attn_runtime_features=SimpleNamespace(chunked_prefill=False),
        max_cuda_graph_batch_size=None,
        input_processor=MagicMock(spec=BaseMultimodalInputProcessor),
    )

    manager = _create_kv_cache_manager(
        model_engine=model_engine,
        kv_cache_manager_cls=Qwen4ExpHybridCacheManager,
        mapping=Mapping(),
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
        tokens_per_block=128,
        max_seq_len=4096,
        max_batch_size=8,
        spec_config=None,
        sparse_attention_config=sparse_config,
        max_num_tokens=1024,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=SimpleNamespace(
            pretrained_config=checkpoint_config,
            quant_config=None,
        ),
        dtype=torch.bfloat16,
        is_draft=False,
    )

    assert isinstance(manager, Qwen4ExpHybridCacheManager)
    assert manager._inforward_min_main_request == 65
    qsa_enabled = isinstance(sparse_config, QSASparseAttentionConfig)
    assert manager._qsa_enabled == qsa_enabled
    assert manager.qsa_index_dim == (96 if qsa_enabled else 0)
    assert manager.qsa_index_kv_heads == (1 if qsa_enabled else 0)
    if not qsa_enabled:
        assert manager._extra_buffers_per_layer(tokens_per_block=128) == {}


def test_qwen4_manager_also_supports_dense_attention(monkeypatch) -> None:
    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, *args, **kwargs: None)
    manager = Qwen4ExpHybridCacheManager(layer_mask=[True])
    assert not manager._qsa_enabled
    assert manager._extra_buffers_per_layer(tokens_per_block=32) == {}


@pytest.mark.parametrize("dtype", (DataType.FLOAT,))
def test_qsa_cache_manager_delegates_regular_kv_layout(
    monkeypatch: pytest.MonkeyPatch, dtype: DataType
) -> None:
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.dtype = dtype
    manager._qsa_enabled = True
    sentinel = torch.empty(0, dtype=torch.int8)
    calls: list[tuple[object, int, str]] = []

    def regular_get_buffers(
        self: MambaHybridCacheManagerV2, layer_idx: int, kv_layout: str
    ) -> torch.Tensor:
        calls.append((self, layer_idx, kv_layout))
        return sentinel

    monkeypatch.setattr(MambaHybridCacheManagerV2, "get_buffers", regular_get_buffers)

    assert manager.get_buffers(7, "HND") is sentinel
    assert calls == [(manager, 7, "HND")]


def test_qsa_uses_regular_attention_for_unsupported_head_dim() -> None:
    """Triton indexes head dims with tl.arange, so non-powers of two go dense."""
    metadata = object.__new__(QSAAttentionMetadata)
    metadata._num_tokens = 1
    metadata.kv_cache_manager = SimpleNamespace(dtype=DataType.BF16)
    # head_dim comes from the module, not from q: q is still the fused QKV here.
    attention = SimpleNamespace(head_dim=96, sparse_params=_sparse_params(), layer_idx=0)

    output = QSASparseHooks().forward(
        attention=attention,
        q=torch.empty((1, 96 * (4 + 2 + 2))),
        k=None,
        v=None,
        attn_metadata=metadata,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_window_size=None,
        attention_mask_data=None,
        mrope_config=None,
        attention_sinks=None,
        relative_attention_bias=None,
        relative_attention_max_distance=0,
        has_lora=False,
        output_gate=None,
        qsa_index_hidden_states=torch.empty((1, 1)),
        qsa_position_ids=torch.zeros((1,), dtype=torch.int32),
    )

    assert output is None


def test_qsa_uses_regular_attention_for_scale_paged_kv_cache() -> None:
    metadata = object.__new__(QSAAttentionMetadata)
    metadata._num_tokens = 1
    metadata.kv_cache_manager = SimpleNamespace(dtype=DataType.NVFP4)
    indexer = SimpleNamespace(project_and_update_cache=lambda *args: torch.empty((1, 4, 128)))
    attention = SimpleNamespace(indexer=indexer, layer_idx=0)

    output = QSASparseHooks().forward(
        attention=attention,
        q=torch.empty((1,)),
        k=None,
        v=None,
        attn_metadata=metadata,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_window_size=None,
        attention_mask_data=None,
        mrope_config=None,
        attention_sinks=None,
        relative_attention_bias=None,
        relative_attention_max_distance=0,
        has_lora=False,
        output_gate=None,
        qsa_index_hidden_states=torch.empty((1, 1)),
        qsa_position_ids=torch.zeros((1,), dtype=torch.int32),
    )

    assert output is None
