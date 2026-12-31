# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytestmark = pytest.mark.cpu_only


@pytest.mark.post_merge
def test_kt_pool_uses_local_heads():
    """Match KT allocation and budget for distinct per-layer heads with TP=4."""
    from tensorrt_llm._torch.attention.backends.sparse.rocket import cache_manager as module

    global_heads = [8, 12]
    local_heads = [2, 3]

    # Supply the parent manager's resolved layout without allocating a GPU KV pool.
    def init_parent(self, *args, **kwargs):
        self.num_kv_heads_per_layer = local_heads
        self.num_local_layers = len(local_heads)
        self.blocks_in_primary_pool = 2
        self.tokens_per_block = 64
        self.head_dim = 128
        self.kv_factor = 2
        self.dtype = module.DataType.HALF

    empty = torch.empty

    def cpu_empty(shape, *, device, dtype):
        assert device == "cuda"
        return empty(shape, device="cpu", dtype=dtype)

    params = module.RocketKVParams(kt_cache_dtype="bfloat16", page_size=4)
    config = SimpleNamespace(to_sparse_params=lambda **kwargs: params)
    with (
        patch.object(module.KVCacheManager, "__init__", init_parent),
        patch.object(module, "BlockManager"),
        patch.object(module.torch, "empty", cpu_empty),
    ):
        manager = module.RocketKVCacheManager(
            SimpleNamespace(enable_block_reuse=False),
            None,
            num_layers=len(local_heads),
            num_kv_heads=global_heads,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=128,
            max_batch_size=1,
            mapping=None,
            sparse_attention_config=config,
        )

    pools = manager.kt_cache_pool_per_layer
    assert [tuple(pool.shape) for pool in pools] == [(2, 16, heads, 256) for heads in local_heads]
    kt_bytes = sum(pool.numel() * pool.element_size() for pool in pools)
    main_bytes_per_token = 2 * sum(local_heads) * 128 * 2
    assert manager.get_cache_bytes_per_token() == main_bytes_per_token + kt_bytes // 128


@pytest.mark.post_merge
@pytest.mark.parametrize("is_gen", [False, True])
def test_dummy_requests_without_free_blocks(is_gen: bool) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.rocket import cache_manager as module

    manager = module.RocketKVCacheManager.__new__(module.RocketKVCacheManager)
    manager.kt_cache_manager = SimpleNamespace(add_tokens=Mock())
    with patch.object(module.KVCacheManager, "get_num_free_blocks", return_value=0) as free_blocks:
        requests = manager.add_dummy_requests([1], token_nums=[8], is_gen=is_gen)

    assert requests is None
    free_blocks.assert_called_once_with()
    manager.kt_cache_manager.add_tokens.assert_not_called()


@pytest.mark.parametrize(
    "use_kv_cache_manager_v2", [pytest.param(False, marks=pytest.mark.post_merge), True]
)
def test_registry_follows_kv_cache_manager_version(use_kv_cache_manager_v2: bool) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.registry import (
        get_sparse_attn_kv_cache_manager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.rocket import (
        RocketKVCacheManager,
        RocketKVCacheManagerV2,
    )
    from tensorrt_llm.llmapi import RocketSparseAttentionConfig

    manager_cls = get_sparse_attn_kv_cache_manager(
        RocketSparseAttentionConfig(), use_kv_cache_manager_v2=use_kv_cache_manager_v2
    )

    expected_cls = RocketKVCacheManagerV2 if use_kv_cache_manager_v2 else RocketKVCacheManager
    assert manager_cls is expected_cls


@pytest.mark.parametrize(
    "enable_block_reuse,enable_swa_scratch_reuse,match",
    [
        (True, False, "block reuse"),
        (False, True, "enable_swa_scratch_reuse"),
    ],
)
def test_v2_rejects_unsupported_kv_cache_config(
    enable_block_reuse: bool, enable_swa_scratch_reuse: bool, match: str
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.rocket import cache_manager as module
    from tensorrt_llm.llmapi import RocketSparseAttentionConfig

    with (
        patch.object(module.KVCacheManagerV2, "__init__") as parent_init,
        pytest.raises(ValueError, match=match),
    ):
        module.RocketKVCacheManagerV2(
            SimpleNamespace(
                enable_block_reuse=enable_block_reuse,
                enable_swa_scratch_reuse=enable_swa_scratch_reuse,
            ),
            None,
            num_layers=1,
            num_kv_heads=8,
            head_dim=128,
            tokens_per_block=32,
            max_seq_len=128,
            max_batch_size=1,
            mapping=None,
            sparse_attention_config=RocketSparseAttentionConfig(page_size=4),
        )
    parent_init.assert_not_called()


@pytest.mark.parametrize("kt_cache_dtype,kt_dtype_bytes", [("float8_e5m2", 1), ("bfloat16", 2)])
@pytest.mark.parametrize("tokens_per_block,page_size", [(32, 4), (32, 64)])
def test_v2_static_cost_adds_kt_rows(
    kt_cache_dtype: str, kt_dtype_bytes: int, tokens_per_block: int, page_size: int
) -> None:
    """The V2 estimate adds the KT bytes the pages hold on top of the plain K/V estimate."""
    from tensorrt_llm._torch.attention.backends.sparse.rocket import RocketKVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi import RocketSparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    num_layers, num_kv_heads, head_dim, tp_size = 4, 8, 128, 2
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_attention_heads=32,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=32 * head_dim,
        ),
        quant_config=None,
        sparse_attention_config=RocketSparseAttentionConfig(
            page_size=page_size, kt_cache_dtype=kt_cache_dtype
        ),
    )
    kwargs = dict(
        num_layers=num_layers,
        tokens_per_block=tokens_per_block,
        max_seq_len=4096,
        max_batch_size=4,
        max_num_tokens=8192,
    )
    mapping = Mapping(world_size=tp_size, tp_size=tp_size, rank=0)

    dense_slope, dense_intercept = KVCacheManagerV2.get_cache_size_per_token(
        model_config, mapping, **kwargs
    )
    slope, intercept = RocketKVCacheManagerV2.get_cache_size_per_token(
        model_config, mapping, **kwargs
    )

    local_kv_hidden = num_kv_heads // tp_size * head_dim
    assert dense_slope == num_layers * 2 * local_kv_hidden * 2
    kt_rows_per_block = math.ceil(tokens_per_block / page_size)
    kt_bytes_per_token = math.ceil(
        num_layers * kt_rows_per_block * 2 * local_kv_hidden * kt_dtype_bytes / tokens_per_block
    )
    assert slope == dense_slope + kt_bytes_per_token
    assert intercept == dense_intercept


def _v2_manager_for_kt_views(converters, num_pools: int = 1, per_layer_page_tables: bool = False):
    from tensorrt_llm._torch.attention.backends.sparse.rocket import RocketKVCacheManagerV2

    manager = RocketKVCacheManagerV2.__new__(RocketKVCacheManagerV2)
    manager.num_local_layers = len(converters)
    manager.num_pools = num_pools
    manager._use_per_layer_page_tables = per_layer_page_tables
    manager.impl = SimpleNamespace(
        get_page_index_converter=lambda local_layer_idx, role: converters[local_layer_idx]
    )
    manager._get_kt_cache_pool_view = Mock(return_value=None)
    return manager


@pytest.mark.parametrize(
    "converters,num_pools,per_layer_page_tables,match",
    [
        ([SimpleNamespace(expansion=2, scale=1)] * 2, 1, False, "page expansion"),
        (
            [SimpleNamespace(expansion=1, scale=1), SimpleNamespace(expansion=1, scale=2)],
            1,
            False,
            "uniform KT cache page-index scale",
        ),
        ([SimpleNamespace(expansion=1, scale=2)] * 2, 2, False, "share one KV page table"),
        ([SimpleNamespace(expansion=1, scale=2)] * 2, 1, True, "share one KV page table"),
    ],
)
def test_v2_kt_views_reject_unsupported_layouts(
    converters, num_pools: int, per_layer_page_tables: bool, match: str
) -> None:
    manager = _v2_manager_for_kt_views(converters, num_pools, per_layer_page_tables)

    with pytest.raises(ValueError, match=match):
        manager._init_kt_cache_views()


def _rocket_llm_args(tmp_path, **kwargs):
    from tensorrt_llm.llmapi import KvCacheConfig, RocketSparseAttentionConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    kwargs.setdefault("kv_cache_config", KvCacheConfig(enable_block_reuse=False))
    return TorchLlmArgs(
        model=tmp_path,
        skip_tokenizer_init=True,
        sparse_attention_config=RocketSparseAttentionConfig(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "feature,match",
    [
        ("chunked_prefill", "enable_chunked_prefill"),
        ("speculative_decoding", "speculative_config"),
        ("disaggregated_serving", "cache_transceiver_config"),
        ("kv_cache_compression", "kv_cache_compression_config"),
        ("block_reuse", "enable_block_reuse"),
        ("swa_scratch_reuse", "enable_swa_scratch_reuse"),
        ("beam_search", "max_beam_width"),
    ],
)
def test_rocket_llm_args_reject_unsupported_features(tmp_path, feature: str, match: str) -> None:
    from tensorrt_llm.llmapi import KvCacheConfig
    from tensorrt_llm.llmapi.llm_args import (
        CacheTransceiverConfig,
        NGramDecodingConfig,
        TriAttentionKvCacheCompressionConfig,
    )

    kwargs = {
        "chunked_prefill": dict(enable_chunked_prefill=True),
        "speculative_decoding": dict(speculative_config=NGramDecodingConfig(max_draft_len=2)),
        "disaggregated_serving": dict(
            cache_transceiver_config=CacheTransceiverConfig(backend="NIXL")
        ),
        "kv_cache_compression": dict(
            kv_cache_compression_config=TriAttentionKvCacheCompressionConfig(
                calibration_path="/calib/test.pt"
            )
        ),
        # Block reuse is enabled by default.
        "block_reuse": dict(kv_cache_config=KvCacheConfig()),
        "swa_scratch_reuse": dict(
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, enable_swa_scratch_reuse=True)
        ),
        "beam_search": dict(max_beam_width=2),
    }[feature]

    with pytest.raises(ValueError, match=f"RocketKV sparse attention does not support .*{match}"):
        _rocket_llm_args(tmp_path, **kwargs)


@pytest.mark.parametrize(
    "kv_cache_kwargs", [{}, {"use_kv_cache_manager_v2": False}], ids=["default", "v1_manager"]
)
def test_rocket_llm_args_accept_supported_config(tmp_path, kv_cache_kwargs: dict) -> None:
    from tensorrt_llm.llmapi import KvCacheConfig

    llm_args = _rocket_llm_args(
        tmp_path, kv_cache_config=KvCacheConfig(enable_block_reuse=False, **kv_cache_kwargs)
    )

    assert llm_args.sparse_attention_config.algorithm == "rocket"


@pytest.mark.parametrize("first_token_committed", [False, True], ids=["in_flight", "committed"])
def test_v1_kt_rows_stay_in_sync_with_kv_tokens(first_token_committed: bool) -> None:
    """V1 KT row and block counts track KV length across both commit orders."""
    from tensorrt_llm._torch.attention.backends.sparse.rocket import cache_manager as module
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.resource_manager import BlockManager

    def make_manager(prompt_budget: int) -> tuple[object, dict[int, int]]:
        manager = module.RocketKVCacheManager.__new__(module.RocketKVCacheManager)
        manager.page_size = 4
        manager.prompt_budget = prompt_budget
        manager.kt_tokens_per_block = 8  # 32-token KV blocks / page_size 4
        manager.kt_cache_manager = BlockManager(num_blocks=8, tokens_per_block=8)
        kv_tokens: dict[int, int] = {}
        manager.get_num_tokens = lambda req: kv_tokens[req.py_request_id]

        def rewind_kv(req, rewind_len: int) -> None:
            kv_tokens[req.py_request_id] -= rewind_len

        manager.rewind_kv_cache = rewind_kv
        return manager, kv_tokens

    def make_req(req_id: int, prompt_len: int) -> SimpleNamespace:
        req = SimpleNamespace(
            py_request_id=req_id,
            prompt_len=prompt_len,
            max_beam_num_tokens=prompt_len,
            state=LlmRequestState.GENERATION_IN_PROGRESS,
        )
        req.get_num_tokens = lambda beam_idx=0: req.max_beam_num_tokens
        return req

    def make_super_prepare(kv_tokens: dict[int, int]):
        def _super_prepare(self, scheduled_batch) -> None:
            for req in scheduled_batch.context_requests:
                kv_tokens[req.py_request_id] = req.prompt_len
            for req in scheduled_batch.generation_requests:
                kv_tokens[req.py_request_id] += 1

        return _super_prepare

    # (a) Prompt length divisible by page_size and within prompt_budget.
    manager_a, kv_a = make_manager(prompt_budget=64)
    req_a = make_req(1, prompt_len=32)
    ctx_a = SimpleNamespace(context_requests=[req_a], generation_requests=[])
    gen_a = SimpleNamespace(context_requests=[], generation_requests=[req_a])
    with patch.object(module.KVCacheManager, "prepare_resources", make_super_prepare(kv_a)):
        manager_a.prepare_resources(ctx_a)
        assert manager_a.kt_cache_manager.num_sequences[1] == 8
        assert len(manager_a.kt_cache_manager.block_ids[1]) == 1
        if first_token_committed:
            req_a.max_beam_num_tokens = 33
            manager_a.update_resources(ctx_a)
            manager_a.prepare_resources(gen_a)
        else:
            manager_a.prepare_resources(gen_a)
            req_a.max_beam_num_tokens = 33
            manager_a.update_resources(ctx_a)
    assert kv_a[1] == 33
    assert manager_a.kt_cache_manager.num_sequences[1] == 9
    assert len(manager_a.kt_cache_manager.block_ids[1]) == 2

    # (b) Prompt longer than a non-page-aligned prompt_budget (64 vs 33).
    manager_b, kv_b = make_manager(prompt_budget=33)
    req_b = make_req(2, prompt_len=64)
    ctx_b = SimpleNamespace(context_requests=[req_b], generation_requests=[])
    gen_b = SimpleNamespace(context_requests=[], generation_requests=[req_b])
    with patch.object(module.KVCacheManager, "prepare_resources", make_super_prepare(kv_b)):
        manager_b.prepare_resources(ctx_b)
        initial_blocks = list(manager_b.kt_cache_manager.block_ids[2])
        assert manager_b.kt_cache_manager.num_sequences[2] == 16
        assert len(initial_blocks) == 2
        if first_token_committed:
            req_b.max_beam_num_tokens = 65
            manager_b.update_resources(ctx_b)
            assert kv_b[2] == 33
            assert manager_b.kt_cache_manager.num_sequences[2] == 9
            assert manager_b.kt_cache_manager.block_ids[2] == initial_blocks
            manager_b.prepare_resources(gen_b)
        else:
            manager_b.prepare_resources(gen_b)
            req_b.max_beam_num_tokens = 65
            manager_b.update_resources(ctx_b)
            assert kv_b[2] == 34
            assert manager_b.kt_cache_manager.num_sequences[2] == 9
            assert manager_b.kt_cache_manager.block_ids[2] == initial_blocks
    assert kv_b[2] == 34
    assert manager_b.kt_cache_manager.num_sequences[2] == 9
    assert manager_b.kt_cache_manager.block_ids[2] == initial_blocks
