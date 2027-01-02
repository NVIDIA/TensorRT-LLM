# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends import interface as interface_module
from tensorrt_llm._torch.attention.backends import trtllm as trtllm_module
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.metadata.draft.base import DraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.dense_linear import DenseLinearDraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.dflash import DFlashDraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.linear import LinearDraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.linear_lengths import LinearDraftLengthsMetadata
from tensorrt_llm._torch.attention.metadata.draft.read_only_lengths import (
    ReadOnlyDraftLengthsMetadata,
)
from tensorrt_llm._torch.attention.metadata.draft.shared_kv_cache_dense_linear import (
    SharedKVCacheDenseLinearDraftMetadata,
)
from tensorrt_llm._torch.attention.metadata.draft.shared_kv_cache_linear import (
    SharedKVCacheLinearDraftMetadata,
)
from tensorrt_llm._torch.attention.metadata.draft.standalone_dspark import (
    StandaloneDSparkDraftMetadata,
)
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import KVCacheLayerSpec, ModelConfig
from tensorrt_llm._torch.pyexecutor.engine.metadata import (
    _get_max_num_heads_per_kv,
    _validate_metadata_v2_swa_scratch_reuse,
    build_attention_metadata,
    build_attention_metadata_v2,
)
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.mapping import CpType, Mapping

pytestmark = pytest.mark.cpu_only


class _AttentionMetadata:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class _AttentionBackend:
    Metadata = _AttentionMetadata


def test_build_attention_metadata_resolves_model_derived_values() -> None:
    sparse_metadata_params = object()
    sparse_attention_config = SimpleNamespace(
        to_sparse_metadata_params=Mock(return_value=sparse_metadata_params)
    )
    pretrained_config = SimpleNamespace(
        num_attention_heads=8,
        num_key_value_heads=[4, 2],
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    model_config = SimpleNamespace(
        pretrained_config=pretrained_config,
        sparse_attention_config=sparse_attention_config,
        enable_flash_mla=True,
    )
    runtime_features = AttentionRuntimeFeatures(cache_reuse=True)

    metadata = build_attention_metadata(
        model_config,
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=2,
        attention_backend=_AttentionBackend,
        attention_runtime_features=runtime_features,
        mapping=object(),
        cache_indirection=None,
    )

    assert metadata.max_num_heads_per_kv == 4
    assert metadata.enable_flash_mla
    assert metadata.enable_context_mla_with_cached_kv
    assert metadata.sparse_metadata_params is sparse_metadata_params
    sparse_attention_config.to_sparse_metadata_params.assert_called_once_with(
        pretrained_config=pretrained_config
    )


@pytest.mark.parametrize("shared_cache", [False, True])
def test_build_attention_metadata_forwards_shared_and_cache_inputs(shared_cache) -> None:
    mapping = object()
    cache_indirection = object()
    kv_cache_manager = object()
    draft_kv_cache_manager = kv_cache_manager if shared_cache else object()
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(),
        sparse_attention_config=None,
        enable_flash_mla=True,
    )

    metadata = build_attention_metadata(
        model_config,
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=2,
        attention_backend=_AttentionBackend,
        attention_runtime_features=AttentionRuntimeFeatures(),
        mapping=mapping,
        cache_indirection=cache_indirection,
        kv_cache_manager=kv_cache_manager,
        draft_kv_cache_manager=draft_kv_cache_manager,
        enable_context_mla_with_cached_kv=True,
        max_num_heads_per_kv=4,
    )

    assert metadata.max_num_requests == 4
    assert metadata.max_num_tokens == 16
    assert metadata.max_num_sequences == 8
    assert metadata.mapping is mapping
    assert metadata.cache_indirection is cache_indirection
    assert metadata.kv_cache_manager is kv_cache_manager
    assert metadata.draft_kv_cache_manager is (None if shared_cache else draft_kv_cache_manager)
    assert metadata.enable_context_mla_with_cached_kv
    assert metadata.max_num_heads_per_kv == 4


@pytest.mark.parametrize(
    ("mla", "cp_size", "override", "expected"),
    [
        pytest.param(True, 2, None, True, id="fresh-helix-mla"),
        pytest.param(True, 1, None, False, id="ordinary-mla"),
        pytest.param(False, 2, None, False, id="helix-non-mla"),
        pytest.param(True, 1, True, True, id="explicit-enable"),
    ],
)
def test_build_attention_metadata_fresh_helix_mla_default(
    mla: bool, cp_size: int, override: bool | None, expected: bool
) -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            kv_lora_rank=512 if mla else None,
            qk_rope_head_dim=64 if mla else None,
        ),
        sparse_attention_config=None,
        enable_flash_mla=False,
    )
    metadata = build_attention_metadata(
        model_config,
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=1,
        attention_backend=_AttentionBackend,
        attention_runtime_features=AttentionRuntimeFeatures(
            cache_reuse=False, chunked_prefill=False
        ),
        mapping=Mapping(world_size=cp_size, cp_size=cp_size, cp_config={"cp_type": CpType.HELIX}),
        cache_indirection=None,
        enable_context_mla_with_cached_kv=override,
    )

    assert metadata.enable_context_mla_with_cached_kv is expected


@pytest.mark.parametrize("algorithm", ["dsa", "deepseek_v4"])
@pytest.mark.parametrize("override", [None, False, True])
@pytest.mark.parametrize(
    ("cache_reuse", "chunked_prefill"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_build_attention_metadata_sparse_helix_preserves_cached_kv_policy(
    algorithm: str, override: bool | None, cache_reuse: bool, chunked_prefill: bool
) -> None:
    sparse_metadata_params = SimpleNamespace(algorithm=algorithm)
    sparse_config = SimpleNamespace(
        algorithm=algorithm,
        to_sparse_metadata_params=Mock(return_value=sparse_metadata_params),
    )
    pretrained_config = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    model_config = SimpleNamespace(
        pretrained_config=pretrained_config,
        sparse_attention_config=sparse_config,
        enable_flash_mla=False,
    )
    metadata = build_attention_metadata(
        model_config,
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=1,
        attention_backend=_AttentionBackend,
        attention_runtime_features=AttentionRuntimeFeatures(
            cache_reuse=cache_reuse, chunked_prefill=chunked_prefill
        ),
        mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
        cache_indirection=None,
        enable_context_mla_with_cached_kv=override,
    )

    expected = cache_reuse or chunked_prefill if override is None else override
    assert metadata.enable_context_mla_with_cached_kv is expected
    assert metadata.sparse_metadata_params is sparse_metadata_params
    sparse_config.to_sparse_metadata_params.assert_called_once_with(
        pretrained_config=pretrained_config
    )


@pytest.mark.parametrize(
    ("cache_reuse", "chunked_prefill"), [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize(
    ("mla", "cp_size", "cp_type"),
    [
        pytest.param(True, 2, CpType.HELIX, id="helix-mla"),
        pytest.param(True, 1, CpType.HELIX, id="ordinary-mla"),
        pytest.param(False, 2, CpType.HELIX, id="helix-non-mla"),
        pytest.param(True, 2, CpType.ULYSSES, id="non-helix-cp-mla"),
    ],
)
def test_build_attention_metadata_explicit_disable(
    mla: bool, cp_size: int, cp_type: CpType, cache_reuse: bool, chunked_prefill: bool
) -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            kv_lora_rank=512 if mla else None,
            qk_rope_head_dim=64 if mla else None,
        ),
        sparse_attention_config=None,
        enable_flash_mla=False,
    )
    constructor = Mock(side_effect=_AttentionMetadata)
    kwargs = dict(
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=1,
        attention_backend=SimpleNamespace(Metadata=constructor),
        attention_runtime_features=AttentionRuntimeFeatures(
            cache_reuse=cache_reuse, chunked_prefill=chunked_prefill
        ),
        mapping=Mapping(world_size=cp_size, cp_size=cp_size, cp_config={"cp_type": cp_type}),
        cache_indirection=None,
        enable_context_mla_with_cached_kv=False,
    )
    if mla and cp_size > 1 and cp_type == CpType.HELIX:
        with pytest.raises(
            ValueError, match="Helix MLA requires enable_context_mla_with_cached_kv"
        ):
            build_attention_metadata(model_config, **kwargs)
        constructor.assert_not_called()
    else:
        metadata = build_attention_metadata(model_config, **kwargs)
        assert metadata.enable_context_mla_with_cached_kv is False
        constructor.assert_called_once()


@pytest.mark.parametrize("sparse_algorithm", [None, "skip_softmax"])
@pytest.mark.parametrize("override", [None, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_build_attention_metadata_helix_mla_preparation_lifecycle(
    monkeypatch: pytest.MonkeyPatch, override: bool | None, rank: int, sparse_algorithm: str | None
) -> None:
    """Run real allocation/preparation logic with only CUDA storage replaced."""
    monkeypatch.setattr(
        interface_module.AttentionMetadata,
        "get_empty",
        staticmethod(
            lambda buffers, tensor_shape, dtype, cache_name, capture_graph=False: torch.zeros(
                tensor_shape, dtype=dtype
            )
        ),
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self.clone())
    monkeypatch.setattr(interface_module, "maybe_pin_memory", lambda tensor: tensor)
    monkeypatch.setattr(trtllm_module, "maybe_pin_memory", lambda tensor: tensor)
    monkeypatch.setattr(trtllm_module, "prefer_pinned", lambda: False)
    monkeypatch.setattr(trtllm_module, "get_model_extra_attrs", lambda: object())
    mapping = Mapping(world_size=2, rank=rank, cp_size=2, cp_config={"cp_type": CpType.HELIX})
    manager = SimpleNamespace(
        mapping=mapping,
        tokens_per_block=16,
        num_pools=1,
        max_blocks_per_seq=8,
        max_seq_len=128,
        keeps_recurrent_state=False,
        host_kv_cache_block_offsets=torch.zeros((1, 3, 2, 8), dtype=torch.int32),
        copy_batch_block_offsets=Mock(),
    )
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        sparse_attention_config=(
            SimpleNamespace(
                algorithm=sparse_algorithm, to_sparse_metadata_params=Mock(return_value=None)
            )
            if sparse_algorithm is not None
            else None
        ),
        enable_flash_mla=False,
    )
    metadata = build_attention_metadata(
        model_config,
        max_batch_size=3,
        max_num_tokens=32,
        max_beam_width=1,
        attention_backend=SimpleNamespace(
            Metadata=partial(
                TrtllmAttentionMetadata,
                workspace=torch.empty(0),
                cuda_graph_workspace=torch.empty(0),
            )
        ),
        attention_runtime_features=AttentionRuntimeFeatures(),
        mapping=mapping,
        cache_indirection=None,
        kv_cache_manager=manager,
        enable_context_mla_with_cached_kv=override,
    )
    global_lengths_storage = metadata.helix_global_kv_lens.data_ptr()
    # Fresh mixed batch, decode-only, then changed fresh context on the same object.
    for lengths, num_contexts, cached in [
        ([17, 3, 1], 2, [0, 0, 9]),
        ([1], 0, [10]),
        ([3, 19, 1], 2, [0, 0, 11]),
    ]:
        metadata.num_contexts = num_contexts
        metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
        metadata.prompt_lens = lengths
        metadata.request_ids = list(range(len(lengths)))
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached)
        metadata.update_helix_param([cached[-1]], [False])
        metadata.prepare()

        assert metadata.helix_global_kv_lens.data_ptr() == global_lengths_storage
        assert metadata.helix_global_kv_lens[:1].tolist() == [cached[-1] + 1]
        assert metadata.num_ctx_cached_tokens == 0
        assert metadata.max_ctx_cached_token_len == 0
        assert metadata.max_ctx_seq_len == max(lengths[:num_contexts], default=0)
        assert metadata.max_ctx_kv_len == metadata.max_ctx_seq_len
        if not num_contexts:
            assert metadata.helix_context_local_slots is None
            continue
        expected_slots = [
            position // 32 * 16 + position % 16 if position // 16 % 2 == rank else -1
            for length in lengths[:num_contexts]
            for position in range(length)
        ]
        assert metadata.helix_context_local_slots.tolist() == expected_slots
        expected_indptr = [0, lengths[0], sum(lengths[:num_contexts])]
        for prefix in ("", "host_"):
            assert getattr(metadata, f"{prefix}ctx_cached_token_indptr")[:3].tolist() == [0, 0, 0]
            for name in ("ctx_uncached_token_indptr", "ctx_kv_indptr"):
                indptr = getattr(metadata, prefix + name)
                assert indptr.dtype == torch.int64
                assert indptr[:3].tolist() == expected_indptr
    assert manager.copy_batch_block_offsets.call_count == 3


def test_build_attention_metadata_dense_sparse_config_rejects_explicit_disable() -> None:
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        sparse_attention_config=SimpleNamespace(algorithm="skip_softmax"),
        enable_flash_mla=False,
    )
    constructor = Mock()
    with pytest.raises(ValueError, match="Helix MLA requires enable_context_mla_with_cached_kv"):
        build_attention_metadata(
            model_config,
            max_batch_size=4,
            max_num_tokens=16,
            max_beam_width=1,
            attention_backend=SimpleNamespace(Metadata=constructor),
            attention_runtime_features=AttentionRuntimeFeatures(),
            mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}),
            cache_indirection=None,
            enable_context_mla_with_cached_kv=False,
        )
    constructor.assert_not_called()


@pytest.mark.parametrize(
    ("head_pairs", "expected_ratio"),
    [([(16, 8), (16, 1)], 16), ([(16, 8), (8, 2)], 4), ([(16, 1), (16, 8)], 16)],
)
def test_metadata_gqa_ratio_uses_model_provided_per_layer_heads(
    head_pairs: list[tuple[int, int]], expected_ratio: int
) -> None:
    class StrictConfig:
        num_hidden_layers = 2

        def __getattribute__(self, name: str) -> object:
            if name in {"num_attention_heads", "num_key_value_heads"}:
                raise RuntimeError(f"global geometry must not be read: {name}")
            return super().__getattribute__(name)

    model_config = ModelConfig(pretrained_config=StrictConfig())
    model_config.set_kv_cache_layer_specs(
        [
            KVCacheLayerSpec(head_dim=256, num_q_heads=q_heads, num_kv_heads=kv_heads)
            for q_heads, kv_heads in head_pairs
        ]
    )
    metadata = build_attention_metadata(
        model_config,
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=1,
        attention_backend=_AttentionBackend,
        attention_runtime_features=AttentionRuntimeFeatures(),
        mapping=object(),
        cache_indirection=None,
    )

    assert metadata.max_num_heads_per_kv == expected_ratio


@pytest.mark.parametrize(
    ("config", "expected_ratio"),
    [
        (SimpleNamespace(num_attention_heads=8, num_key_value_heads=2), 4),
        (SimpleNamespace(num_attention_heads=8, num_key_value_heads=[4, 2]), 4),
        (SimpleNamespace(num_attention_heads=8, num_key_value_heads=[None, 0]), 1),
        (SimpleNamespace(), 1),
    ],
)
def test_metadata_gqa_ratio_preserves_flat_config_fallback(
    config: SimpleNamespace, expected_ratio: int
) -> None:
    assert _get_max_num_heads_per_kv(SimpleNamespace(pretrained_config=config)) == expected_ratio


@pytest.mark.parametrize(
    ("sm_version", "is_csa2", "expect_error"),
    [
        (89, False, True),
        (120, False, True),
        (90, False, False),
        (100, False, False),
        (120, True, False),
    ],
)
def test_validate_metadata_v2_swa_scratch_reuse_sm_gate(
    monkeypatch: pytest.MonkeyPatch, sm_version: int, is_csa2: bool, expect_error: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    monkeypatch.setattr(trtllm_module, "get_sm_version", lambda: sm_version)
    manager = object.__new__(KVCacheManagerV2)
    manager.enable_swa_scratch_reuse = True
    if expect_error:
        with pytest.raises(ValueError, match="SWA scratch reuse"):
            _validate_metadata_v2_swa_scratch_reuse(manager, None, is_csa2=is_csa2)
    else:
        _validate_metadata_v2_swa_scratch_reuse(manager, None, is_csa2=is_csa2)


@pytest.fixture
def call_builder() -> partial:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    return partial(
        build_attention_metadata_v2,
        model_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(is_encoder_decoder=False),
            sparse_attention_config=None,
            enable_flash_mla=False,
            is_generation=True,
        ),
        max_batch_size=2,
        max_num_tokens=16,
        max_beam_width=1,
        attention_backend=TrtllmAttention,
        attention_runtime_features=AttentionRuntimeFeatures(),
        mapping=Mapping(world_size=1),
        kv_cache_manager=SimpleNamespace(),
        draft_kv_cache_manager=None,
        spec_config=None,
    )


def test_build_attention_metadata_v2_rejections(
    monkeypatch: pytest.MonkeyPatch, call_builder: partial
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
    from tensorrt_llm._torch.attention.metadata.base import UnsupportedMetadataConfiguration

    class _OtherBackend:
        Metadata = _AttentionMetadata

    with pytest.raises(UnsupportedMetadataConfiguration, match="attention backend"):
        call_builder(attention_backend=_OtherBackend)

    with pytest.raises(UnsupportedMetadataConfiguration, match="encoder"):
        call_builder(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(is_encoder_decoder=True),
                sparse_attention_config=None,
                enable_flash_mla=False,
                is_generation=True,
            )
        )

    with pytest.raises(UnsupportedMetadataConfiguration, match="beam search"):
        call_builder(max_beam_width=2)

    with pytest.raises(UnsupportedMetadataConfiguration, match="Helix"):
        call_builder(mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX}))

    with pytest.raises(UnsupportedMetadataConfiguration, match="FlashMLA"):
        call_builder(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(is_encoder_decoder=False),
                sparse_attention_config=None,
                enable_flash_mla=True,
                is_generation=True,
            )
        )

    with pytest.raises(UnsupportedMetadataConfiguration, match="FP4 MLA"):
        call_builder(kv_cache_manager=SimpleNamespace(fp4_mla_layout=object()))
    with pytest.raises(UnsupportedMetadataConfiguration, match="FP4 MLA"):
        call_builder(draft_kv_cache_manager=SimpleNamespace(fp4_mla_layout=object()))

    with pytest.raises(UnsupportedMetadataConfiguration, match="mixed-precision"):
        call_builder(kv_cache_manager=SimpleNamespace(mixed_precision_high_layers=[0]))
    with pytest.raises(UnsupportedMetadataConfiguration, match="mixed-precision"):
        call_builder(draft_kv_cache_manager=SimpleNamespace(mixed_precision_high_layers=[0]))

    with pytest.raises(UnsupportedMetadataConfiguration, match="CSA2 remote-tail replay"):
        call_builder(
            attention_backend=CSA2TrtllmAttention,
            kv_cache_manager=SimpleNamespace(bounded_replay_on_generation=True),
            is_disagg=True,
        )

    with pytest.raises(UnsupportedMetadataConfiguration, match="MSA KV cache offload"):
        call_builder(
            attention_backend=MiniMaxM3MsaSparseAttention,
            kv_cache_manager=SimpleNamespace(_enable_kv_cache_offload=True),
        )

    with pytest.raises(UnsupportedMetadataConfiguration, match="tree speculative decoding"):
        call_builder(
            spec_config=SimpleNamespace(
                spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
                is_linear_tree=False,
                use_dynamic_tree=True,
                max_draft_len=3,
            )
        )

    with pytest.raises(UnsupportedMetadataConfiguration, match="speculative decoding mode"):
        call_builder(
            spec_config=SimpleNamespace(
                spec_dec_mode=SpeculativeDecodingMode.NGRAM,
                is_linear_tree=True,
                max_draft_len=3,
            )
        )

    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 100)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(UnsupportedMetadataConfiguration, match="multi-query spec-dec.*SM90"):
        call_builder(
            spec_config=SimpleNamespace(
                spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
                is_linear_tree=True,
                max_draft_len=3,
            )
        )


def test_build_attention_metadata_v2_minimax_m3_eagle3(
    monkeypatch: pytest.MonkeyPatch, call_builder: partial
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
    from tensorrt_llm._torch.attention.metadata.base import UnsupportedMetadataConfiguration

    build = Mock()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr("tensorrt_llm._torch.attention.metadata.base.build_metadata", build)
    build_m3 = partial(call_builder, attention_backend=MiniMaxM3MsaSparseAttention)
    eagle3 = SimpleNamespace(
        spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
        is_linear_tree=True,
        max_draft_len=3,
    )
    assert build_m3(spec_config=eagle3) is build.return_value
    call_builder.keywords["model_config"].modeling_v2_target = object
    assert build_m3() is build.return_value
    with pytest.raises(
        UnsupportedMetadataConfiguration, match="MiniMax-M3 Modeling V2 with Eagle3"
    ):
        build_m3(spec_config=eagle3)


@pytest.mark.parametrize(
    ("mode", "cache", "embedded", "expected"),
    [
        (
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
            "absent",
            False,
            SharedKVCacheLinearDraftMetadata,
        ),
        (
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
            "identical",
            False,
            SharedKVCacheLinearDraftMetadata,
        ),
        (
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
            "read_only",
            False,
            SharedKVCacheLinearDraftMetadata,
        ),
        (SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL, "separate", False, LinearDraftMetadata),
        (
            SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            "absent",
            False,
            SharedKVCacheDenseLinearDraftMetadata,
        ),
        (
            SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            "identical",
            False,
            SharedKVCacheDenseLinearDraftMetadata,
        ),
        (SpeculativeDecodingMode.EAGLE3_ONE_MODEL, "separate", False, DenseLinearDraftMetadata),
        (SpeculativeDecodingMode.DFLASH, "absent", False, None),
        (SpeculativeDecodingMode.DFLASH, "identical", False, None),
        (SpeculativeDecodingMode.DFLASH, "separate", False, DFlashDraftMetadata),
        (SpeculativeDecodingMode.DSPARK, "absent", False, None),
        (SpeculativeDecodingMode.DSPARK, "identical", False, None),
        (SpeculativeDecodingMode.DSPARK, "separate", False, StandaloneDSparkDraftMetadata),
        (SpeculativeDecodingMode.DSPARK, "separate", True, None),
        (SpeculativeDecodingMode.SA, "absent", False, None),
    ],
)
def test_build_attention_metadata_v2_selects_draft(
    monkeypatch: pytest.MonkeyPatch,
    call_builder: partial,
    mode: SpeculativeDecodingMode,
    cache: Literal["absent", "identical", "separate", "read_only"],
    embedded: bool,
    expected: type[DraftMetadata] | None,
) -> None:
    build = Mock()
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 90)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr("tensorrt_llm._torch.attention.metadata.base.build_metadata", build)
    target = SimpleNamespace()
    draft = {
        "absent": None,
        "identical": target,
        "separate": SimpleNamespace(),
        "read_only": None,
    }[cache]
    call_builder(
        kv_cache_manager=target,
        draft_kv_cache_manager=draft,
        spec_config=SimpleNamespace(
            spec_dec_mode=mode,
            is_linear_tree=True,
            max_draft_len=3,
            draft_is_embedded_in_target=embedded,
            _use_shared_kv_cache=cache == "read_only",
        ),
    )
    build.assert_called_once()
    metadata_types, inputs = build.call_args.args
    expected_types = {expected} if expected is not None else set()
    if mode in (
        SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
        SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
    ):
        expected_types.add(
            ReadOnlyDraftLengthsMetadata if cache == "read_only" else LinearDraftLengthsMetadata
        )
    assert {cls for cls in metadata_types if issubclass(cls, DraftMetadata)} == expected_types
    assert inputs.draft_kv_cache_manager is draft
    assert inputs.max_draft_tokens == 3


def test_build_attention_metadata_v2_attaches_recurrent_state_via_keeps_recurrent_state(
    monkeypatch: pytest.MonkeyPatch, call_builder: partial
) -> None:
    from tensorrt_llm._torch.attention.metadata import base as metadata_base
    from tensorrt_llm._torch.attention.metadata.recurrent import RecurrentStateMetadata
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        BaseMambaCacheManager,
    )

    class _RecurrentManager:
        keeps_recurrent_state = True

    manager = _RecurrentManager()
    assert not isinstance(manager, BaseMambaCacheManager)

    captured: dict[str, Any] = {}
    sentinel_metadata = object()
    sentinel_mamba_cls = type("_FakeMambaMetadata", (), {})

    def _fake_build_metadata(metadata_types: list[type], engine_inputs: Any) -> Any:
        captured["metadata_types"] = list(metadata_types)
        captured["engine_inputs"] = engine_inputs
        return sentinel_metadata

    monkeypatch.setattr(metadata_base, "build_metadata", _fake_build_metadata)
    claim = Mock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.engine.metadata.claim_attention_metadata", claim
    )

    result = call_builder(kv_cache_manager=manager, mamba_metadata_cls=sentinel_mamba_cls)
    assert result is sentinel_metadata
    claim.assert_called_once_with(result)
    assert RecurrentStateMetadata in captured["metadata_types"]
    assert captured["engine_inputs"].mamba_metadata_cls is sentinel_mamba_cls
