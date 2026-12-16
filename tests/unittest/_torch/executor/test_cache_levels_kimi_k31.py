# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Modeling V2 routing & Kimi K3.1 Pro (DSA hybrid manager + DFlash2) on Virtual Cache Levels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, _check_cache_levels
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default.modeling import (
    ModelingV2KimiK31ProMxfp4Sm10xDefault,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling import (
    ModelingV2KimiK31ProMxfp4Sm103Dep,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.modeling import (
    K31TepHybridCacheManager,
    ModelingV2KimiK31ProMxfp4Sm103Tep,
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
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import K31_RUNTIME_HOOKS
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    COLD_PAGE_ALGORITHM,
    COLD_PAGE_BLOB,
    MODELING_V2_MANAGER,
    MODELING_V2_READER,
    CacheLevelsFacts,
    LowFormat,
    choose_before_load,
    choose_levels,
    modeling_v2_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    CacheLevelsRecordCodecProvider,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.sparse import CacheLevelsBatch
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    KvCacheConfig,
    KvCacheLevelsConfig,
)


def _mock_llm_args(*, kv_cache_config, compression=None, sparse_config=None):
    return SimpleNamespace(
        kv_cache_config=kv_cache_config,
        kv_cache_compression_config=compression,
        sparse_attention_config=sparse_config,
        attn_backend="TRTLLM",
        max_beam_width=1,
        context_parallel_size=1,
        enable_locality_domains=False,
        kv_connector_config=None,
    )


def _mock_kv_config(dtype="fp8", *, reuse_policy="all_reusable", enable_block_reuse=True):
    mixed = SimpleNamespace(first_n=256, last_n=256, high="fp8", low="nvfp4")
    return SimpleNamespace(
        dtype=dtype,
        mixed_precision_kv=mixed if dtype.startswith("mixed_") else None,
        use_kv_cache_manager_v2=True,
        enable_block_reuse=enable_block_reuse,
        pool_ratio=None,
        mixed_precision_reuse="default",
        block_reuse_config=SimpleNamespace(policy=reuse_policy),
        enable_kv_pool_rebalance=False,
        remote_cache_config=None,
        host_cache_size=1 << 30,
    )


class _DummyManager:
    @classmethod
    def cache_levels_low_formats(cls, facts):
        return (LowFormat("fp8rope", True, None), LowFormat(COLD_PAGE_BLOB, False, None))


class _DeclaredManager(_DummyManager):
    cache_levels_modeling_v2_reader = "gather"


@pytest.mark.parametrize(
    "target_cls,expected_mgr",
    [
        (ModelingV2KimiK31ProMxfp4Sm10xDefault, KimiK3DSAHybridCacheManager),
        (ModelingV2KimiK31ProNvfp4Sm10xDefault, KimiK3DSAHybridCacheManager),
        (ModelingV2KimiK31ProMxfp4Sm103Dep, KimiK3DSAHybridCacheManager),
        (ModelingV2KimiK31ProMxfp4Sm103Tep, K31TepHybridCacheManager),
    ],
)
def test_kimi_k31_targets_resolve_via_runtime_hooks_without_duplicate_attr(
    target_cls, expected_mgr
) -> None:
    assert not hasattr(target_cls, MODELING_V2_MANAGER)
    resolved = modeling_v2_manager_cls(target_cls)
    assert resolved is expected_mgr
    assert resolved.cache_levels_sparse_record_format == "fp8rope"
    assert getattr(resolved, MODELING_V2_READER) == "gather"


def test_modeling_v2_router_and_plan_compatibility() -> None:
    class _UndeclaredTarget:
        runtime_hooks = SimpleNamespace(kv_cache_manager_cls=_DummyManager)

    class _DeclaredTarget:
        runtime_hooks = SimpleNamespace(kv_cache_manager_cls=_DeclaredManager)

    # Legacy cold_page (no gpu.lo) runs on any Modeling V2 target.
    legacy_comp = SimpleNamespace(
        algorithm=COLD_PAGE_ALGORITHM, cold_page_v2=False, mixed_precision_high_window=None
    )
    legacy_args = _mock_llm_args(kv_cache_config=_mock_kv_config("fp8"), compression=legacy_comp)
    _check_cache_levels(_UndeclaredTarget, legacy_args)
    legacy_choice = choose_levels(
        legacy_args,
        SimpleNamespace(modeling_v2_target=_UndeclaredTarget, quant_config=None),
        _DummyManager,
        CacheLevelsFacts(kv_cache_config=legacy_args.kv_cache_config, modeling_v2_target=True),
    )
    assert legacy_choice is not None and legacy_choice.runs and not legacy_choice.gpu_lo

    # Encoded GPU level refuses undeclared targets and accepts declared targets & K31 hooks.
    cold_v2_comp = SimpleNamespace(
        algorithm=COLD_PAGE_ALGORITHM, cold_page_v2=True, mixed_precision_high_window=None
    )
    for args in (
        _mock_llm_args(kv_cache_config=_mock_kv_config("mixed_nvfp4_fp8")),
        _mock_llm_args(kv_cache_config=_mock_kv_config("fp8"), compression=cold_v2_comp),
    ):
        with pytest.raises(NoTarget, match=MODELING_V2_MANAGER):
            _check_cache_levels(_UndeclaredTarget, args)
        _check_cache_levels(_DeclaredTarget, args)
        _check_cache_levels(SimpleNamespace(runtime_hooks=K31_RUNTIME_HOOKS), args)

    mixed_args = _mock_llm_args(kv_cache_config=_mock_kv_config("mixed_nvfp4_fp8"))
    choice = choose_levels(
        mixed_args,
        SimpleNamespace(modeling_v2_target=_DeclaredTarget, quant_config=None),
        _DummyManager,
        CacheLevelsFacts(kv_cache_config=mixed_args.kv_cache_config, modeling_v2_target=True),
    )
    assert (
        choice is not None
        and choice.runs
        and choice.gpu_lo
        and choice.manager_cls is _DeclaredManager
    )


@pytest.mark.parametrize(
    "reuse_policy,enable_reuse",
    [
        ("all_reusable", True),
        ("per_conversation", True),
        ("per_request", True),
        ("all_reusable", False),
    ],
)
def test_mixed_precision_accepts_all_reuse_policies_and_reuse_off(
    reuse_policy, enable_reuse
) -> None:
    args = _mock_llm_args(
        kv_cache_config=_mock_kv_config(
            "mixed_nvfp4_fp8", reuse_policy=reuse_policy, enable_block_reuse=enable_reuse
        )
    )
    choice = choose_levels(
        args,
        SimpleNamespace(modeling_v2_target=None, quant_config=None),
        _DummyManager,
        CacheLevelsFacts(kv_cache_config=args.kv_cache_config),
    )
    assert choice is not None and choice.runs and choice.gpu_lo


@pytest.mark.parametrize("is_cold_page_v2", [False, True])
def test_kimi_k31_choose_levels_enables_fp8rope_with_dflash(monkeypatch, is_cold_page_v2) -> None:
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    sparse_cfg = DeepSeekSparseAttentionConfig(algorithm="dsa")
    if is_cold_page_v2:
        kv_cfg = KvCacheConfig(
            dtype="fp8",
            enable_block_reuse=True,
            host_cache_size=1 << 30,
            use_kv_cache_manager_v2=True,
            cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.5),
        )
        comp = SimpleNamespace(
            algorithm=COLD_PAGE_ALGORITHM,
            quant="nvfp4",
            cold_page_v2=True,
            mixed_precision_high_window=None,
        )
    else:
        kv_cfg = KvCacheConfig(
            dtype="mixed_nvfp4_fp8",
            mixed_precision_first_n=4,
            mixed_precision_last_n=4,
            enable_block_reuse=True,
            use_kv_cache_manager_v2=True,
            cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.75),
        )
        comp = None
    dflash_spec = SimpleNamespace(
        decoding_type="DFlash",
        max_draft_len=4,
        spec_dec_mode=SimpleNamespace(
            is_mtp_eagle_one_model=lambda: False, is_eagle3_one_model=lambda: False, name="DFLASH"
        ),
    )
    args = _mock_llm_args(kv_cache_config=kv_cfg, compression=comp, sparse_config=sparse_cfg)
    model_cfg = SimpleNamespace(
        modeling_v2_target=ModelingV2KimiK31ProMxfp4Sm103Dep, sparse_attention_config=sparse_cfg
    )
    facts = CacheLevelsFacts(
        kv_cache_config=kv_cfg,
        kv_dtype=DataType.FP8,
        attn_backend="TRTLLM",
        sm_version=103,
        modeling_v2_target=True,
        spec_config=dflash_spec,
        sparse_attention_config=sparse_cfg,
        compression_config=comp,
        max_beam_width=1,
    )
    choice = choose_levels(args, model_cfg, KimiK3DSAHybridCacheManager, facts)
    assert choice is not None and choice.runs and choice.gpu_lo and choice.low_format == "fp8rope"


def test_k31_mla_attention_gather_dispatch_and_dual_pool_decode_logits(monkeypatch) -> None:
    gathered = torch.tensor([[10, 11]], dtype=torch.int32)
    calls = []

    class _FakeLevels(CacheLevelsBatch):
        def __init__(self) -> None:
            pass

        def needs_gather(self, is_gen: bool) -> bool:
            return True

        def gather_rows(self, attn, meta, topk, fwd_args, is_gen):
            fwd_args.sparse_runtime_params.aux_kv_cache_pool_ptr = 0xDEADBEEF
            calls.append((is_gen, topk.tolist(), attn.indexer._gen_pool_remap))
            return gathered

    attn = object.__new__(K31MLAAttention)
    attn._k31_predicted_topk, attn._k31_perf = None, True
    attn.indexer = SimpleNamespace(
        _gen_rows_paged=False,
        _gen_pool_remap=None,
        forward_from_projected=lambda *args, **kwargs: torch.tensor([[0, 1]], dtype=torch.int32),
    )
    attn.get_local_layer_idx = lambda _meta: 0
    kv_mgr = SimpleNamespace(get_primary_pool_page_index_params=lambda _idx: (24, 0))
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
    assert torch.equal(
        attn.sparse_attn_predict(
            torch.zeros((1, 4)), meta, True, SimpleNamespace(indexer_intermediates=None)
        ),
        gathered,
    )
    assert attn._k31_aux_kv_cache_pool_ptr == 0xDEADBEEF and calls == [(True, [[0, 1]], None)]

    # Codec provider & choose_before_load via Modeling V2 target + single-pass dual-pool bit-30 mask.
    kv_cfg = KvCacheConfig(
        dtype="mixed_nvfp4_fp8",
        mixed_precision_first_n=4,
        mixed_precision_last_n=4,
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.75),
    )
    assert isinstance(
        KimiK3DSAHybridCacheManager.create_cache_levels_codec_provider(
            "fp8rope", None, kv_cfg, None
        ),
        CacheLevelsRecordCodecProvider,
    )
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    sparse_cfg = DeepSeekSparseAttentionConfig(algorithm="dsa")
    choice = choose_before_load(
        _mock_llm_args(kv_cache_config=kv_cfg, sparse_config=sparse_cfg),
        SimpleNamespace(
            modeling_v2_target=ModelingV2KimiK31ProMxfp4Sm103Dep,
            sparse_attention_config=sparse_cfg,
            pretrained_config=SimpleNamespace(
                model_type="kimi_k31", architectures=["KimiK31ForConditionalGeneration"]
            ),
        ),
    )
    assert choice is not None and choice.runs and choice.gpu_lo and choice.low_format == "fp8rope"

    batch = CacheLevelsBatch.__new__(CacheLevelsBatch)
    batch._is_cuda_graph, batch.gen_has_level1, batch._gen_decode_cache = False, True, {}
    batch.block_table = torch.tensor([[-1, 7, -1], [3, -1, 5]], dtype=torch.int32)
    batch.reader = SimpleNamespace(layout=SimpleNamespace(tokens_per_block=64))
    batch.indexer_key_view = lambda _idx, _meta: "LO_VIEW"
    hi_bt = torch.tensor([[10, -1, 12, 13], [-1, 21, -1, 23]], dtype=torch.int32)
    captured = {}

    def run_dual(kc_hi, kc_lo, merged_bt):
        captured["args"] = (kc_hi, kc_lo, merged_bt.clone())
        return torch.zeros((2, 4))

    out = batch.decode_logits(
        None,
        SimpleNamespace(num_contexts=0, num_seqs=2, num_generations=2, is_ragged_verify=False),
        lambda *a: (_ for _ in ()).throw(AssertionError("unexpected two-pass")),
        "HI_VIEW",
        hi_bt,
        run_dual_logits=run_dual,
    )
    assert out.shape == (2, 4) and captured["args"][:2] == ("HI_VIEW", "LO_VIEW")
    assert torch.equal(
        captured["args"][2],
        torch.tensor(
            [[10, 7 | 0x40000000, 12, 13], [3 | 0x40000000, 21, 5 | 0x40000000, 23]],
            dtype=torch.int32,
        ),
    )
