# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi K3.1 Pro (Modeling V2 + DSA hybrid manager + DFlash2) on Virtual Cache Levels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default.modeling import (
    ModelingV2KimiK31ProMxfp4Sm10xDefault,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling import (
    ModelingV2KimiK31ProMxfp4Sm103Dep,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_10x__default.modeling import (
    ModelingV2KimiK31ProNvfp4Sm10xDefault,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_attention import (
    K31MLAAttention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    CacheLevelsFacts,
    choose_levels,
    modeling_v2_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.sparse import CacheLevelsBatch
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    KvCacheConfig,
    KvCacheLevelsConfig,
)


@pytest.mark.parametrize(
    "target_cls",
    [
        ModelingV2KimiK31ProMxfp4Sm10xDefault,
        ModelingV2KimiK31ProNvfp4Sm10xDefault,
        ModelingV2KimiK31ProMxfp4Sm103Dep,
    ],
)
def test_kimi_k31_targets_declare_gather_cache_manager(target_cls) -> None:
    resolved = modeling_v2_manager_cls(target_cls)
    assert resolved is KimiK3DSAHybridCacheManager
    assert resolved.cache_levels_sparse_record_format == "fp8rope"
    assert resolved.cache_levels_modeling_v2_reader == "gather"


@pytest.mark.parametrize(
    "feature_kwargs",
    [
        dict(
            kv_cache_config=KvCacheConfig(
                dtype="mixed_nvfp4_fp8",
                mixed_precision_first_n=4,
                mixed_precision_last_n=4,
                enable_block_reuse=True,
                use_kv_cache_manager_v2=True,
                cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.75),
            ),
            kv_cache_compression_config=None,
        ),
        dict(
            kv_cache_config=KvCacheConfig(
                dtype="fp8",
                enable_block_reuse=True,
                host_cache_size=1 << 30,
                use_kv_cache_manager_v2=True,
                cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.5),
            ),
            kv_cache_compression_config=SimpleNamespace(
                algorithm="quantization_for_cold_page",
                quant="nvfp4",
                cold_page_v2=True,
                mixed_precision_high_window=None,
            ),
        ),
    ],
)
def test_kimi_k31_choose_levels_enables_fp8rope_with_dflash(monkeypatch, feature_kwargs) -> None:
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    sparse_cfg = DeepSeekSparseAttentionConfig(algorithm="dsa")
    dflash_spec = SimpleNamespace(
        decoding_type="DFlash",
        max_draft_len=4,
        spec_dec_mode=SimpleNamespace(
            is_mtp_eagle_one_model=lambda: False,
            is_eagle3_one_model=lambda: False,
            name="DFLASH",
        ),
    )
    llm_args = SimpleNamespace(
        kv_cache_config=feature_kwargs["kv_cache_config"],
        kv_cache_compression_config=feature_kwargs["kv_cache_compression_config"],
        sparse_attention_config=sparse_cfg,
        attn_backend="TRTLLM",
        max_beam_width=1,
        context_parallel_size=1,
        enable_locality_domains=False,
        kv_connector_config=None,
    )
    model_config = SimpleNamespace(
        modeling_v2_target=ModelingV2KimiK31ProMxfp4Sm103Dep,
        sparse_attention_config=sparse_cfg,
    )
    facts = CacheLevelsFacts(
        kv_cache_config=llm_args.kv_cache_config,
        kv_dtype=DataType.FP8,
        attn_backend="TRTLLM",
        sm_version=103,
        modeling_v2_target=True,
        spec_config=dflash_spec,
        sparse_attention_config=sparse_cfg,
        compression_config=llm_args.kv_cache_compression_config,
        max_beam_width=1,
    )
    choice = choose_levels(llm_args, model_config, KimiK3DSAHybridCacheManager, facts)
    assert choice is not None
    assert not choice.keeps_mains_code, f"Unexpected refusal reasons: {choice.reasons}"
    assert choice.gpu_lo is True
    assert choice.low_format == "fp8rope"


def test_k31_mla_attention_dispatches_to_cache_levels_gather() -> None:
    gathered = torch.tensor([[10, 11]], dtype=torch.int32)
    calls = []

    class _FakeLevels(CacheLevelsBatch):
        def __init__(self) -> None:
            pass

        def needs_gather(self, is_gen: bool) -> bool:
            return True

        def gather_rows(self, attn, meta, topk, fwd_args, is_gen):
            assert fwd_args is not None and hasattr(fwd_args, "sparse_runtime_params")
            fwd_args.sparse_runtime_params.aux_kv_cache_pool_ptr = 0xDEADBEEF
            calls.append((is_gen, topk.tolist(), attn.indexer._gen_pool_remap))
            return gathered

    class _FakeIndexer:
        _gen_rows_paged = False
        _gen_pool_remap = None

        def forward_from_projected(self, meta, q, inter, is_generation):
            return torch.tensor([[0, 1]], dtype=torch.int32)

    attn = object.__new__(K31MLAAttention)
    attn._k31_predicted_topk = None
    attn._k31_perf = True
    attn.indexer = _FakeIndexer()
    attn.get_local_layer_idx = lambda meta: 0

    kv_mgr = SimpleNamespace(get_primary_pool_page_index_params=lambda idx: (24, 0))
    fake_levels = _FakeLevels()
    fake_levels.manager = kv_mgr
    meta = SimpleNamespace(
        num_ctx_tokens=0,
        num_tokens=1,
        shared_topk_indices=None,
        cache_levels=fake_levels,
        _cached_block_table_gen=torch.zeros((1, 2), dtype=torch.int32),
        _cached_tokens_per_block=64,
        _ensure_pool_view_cached=lambda: None,
        kv_cache_manager=kv_mgr,
    )
    out = attn.sparse_attn_predict(
        torch.zeros((1, 4)),
        meta,
        True,
        SimpleNamespace(indexer_intermediates=None),
    )
    assert torch.equal(out, gathered)
    assert attn._k31_aux_kv_cache_pool_ptr == 0xDEADBEEF
    assert calls == [(True, [[0, 1]], None)]


def test_k31_codec_provider_and_choose_before_load(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import choose_before_load
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
        CacheLevelsRecordCodecProvider,
    )

    kv_cfg = KvCacheConfig(
        dtype="mixed_nvfp4_fp8",
        mixed_precision_first_n=4,
        mixed_precision_last_n=4,
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.75),
    )
    provider = KimiK3DSAHybridCacheManager.create_cache_levels_codec_provider(
        "fp8rope", None, kv_cfg, None
    )
    assert isinstance(provider, CacheLevelsRecordCodecProvider)

    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    sparse_cfg = DeepSeekSparseAttentionConfig(algorithm="dsa")
    llm_args = SimpleNamespace(
        kv_cache_config=kv_cfg,
        kv_cache_compression_config=None,
        sparse_attention_config=sparse_cfg,
        attn_backend="TRTLLM",
        max_beam_width=1,
        context_parallel_size=1,
        enable_locality_domains=False,
        kv_connector_config=None,
    )
    # No built-in pretrained_config model class: choose_before_load must resolve via modeling_v2_target!
    model_config = SimpleNamespace(
        modeling_v2_target=ModelingV2KimiK31ProMxfp4Sm103Dep,
        sparse_attention_config=sparse_cfg,
        pretrained_config=SimpleNamespace(
            model_type="kimi_k31", architectures=["KimiK31ForConditionalGeneration"]
        ),
    )
    choice = choose_before_load(llm_args, model_config)
    assert choice is not None and not choice.keeps_mains_code
    assert choice.low_format == "fp8rope" and choice.gpu_lo is True


def test_decode_logits_dual_pool_single_pass_merges_and_skips_level1_columns():
    import torch

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.sparse import CacheLevelsBatch

    batch = CacheLevelsBatch.__new__(CacheLevelsBatch)
    batch._is_cuda_graph = False
    batch.gen_has_level1 = True
    batch._gen_decode_cache = {}
    batch._level1_columns_ready = False
    batch.level1_columns = None
    # Deliberately narrower table1 (width 3) vs block_table (width 4) to verify NO_PAGE padding.
    batch.block_table = torch.tensor([[-1, 7, -1], [3, -1, 5]], dtype=torch.int32)
    batch.reader = SimpleNamespace(layout=SimpleNamespace(tokens_per_block=64))
    batch.indexer_key_view = lambda indexer, metadata: "LO_VIEW"

    metadata = SimpleNamespace(
        num_contexts=0, num_seqs=2, num_generations=2, is_ragged_verify=False
    )
    hi_bt = torch.tensor([[10, -1, 12, 13], [-1, 21, -1, 23]], dtype=torch.int32)
    captured = {}

    def run_dual(kc_hi, kc_lo, merged_bt):
        captured["args"] = (kc_hi, kc_lo, merged_bt.clone())
        return torch.zeros((2, 4))

    def fail_two_pass(*args):
        raise AssertionError("two-pass fallback should not run when run_dual_logits is provided")

    out = batch.decode_logits(
        None, metadata, fail_two_pass, "HI_VIEW", hi_bt, run_dual_logits=run_dual
    )
    assert out.shape == (2, 4)
    assert batch._level1_columns_ready is False
    assert batch.level1_columns is None
    kc_hi, kc_lo, merged = captured["args"]
    assert kc_hi == "HI_VIEW" and kc_lo == "LO_VIEW"
    expected = torch.tensor(
        [[10, 7 | 0x40000000, 12, 13], [3 | 0x40000000, 21, 5 | 0x40000000, 23]],
        dtype=torch.int32,
    )
    assert torch.equal(merged, expected)
