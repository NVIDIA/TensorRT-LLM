# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SWA DSpark draft KV budget sizing, disagg init, and manager reuse hook."""

import math
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
    MiniMaxM3KVCacheManagerV2,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.worker import (
    MistralLarge4DSparkWorker,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (
    modeling as sm103_dep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (
    modeling as sm103_tep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp import (
    modeling as sm103_tp_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep import (
    modeling as sm107_dep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tep import (
    modeling as sm107_tep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (
    modeling as sm107_tp_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4PerfCacheManager,
)
from tensorrt_llm._torch.pyexecutor._util import (
    CacheCost,
    KvCacheCreator,
    _derive_draft_max_attention_window,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
    _draft_slot_trail_tokens,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

_MAX_SEQ_LEN = 1_048_576
_GIB = 1 << 30
_SWA_WINDOW = 2048
_PAGE_SIZE = 32
_DRAFT_SLOT_BYTES = 3 * (512 + 64) * 2 * _PAGE_SIZE
_POOL_GRANULARITY = 2 << 20


def _make_dspark_spec_config() -> DSparkDecodingConfig:
    cfg = DSparkDecodingConfig(
        max_draft_len=3,
        speculative_model="/unused/checkpoint",
    )
    cfg._draft_model_config = {
        "n_layers": 3,
        "ragged_attention": "2048,2048,2048",
    }
    return cfg


def _make_creator(
    *,
    draft_pretrained: object | None,
    manager_cls: type = MistralLarge4PerfCacheManager,
    target_pretrained: PretrainedConfig | None = None,
    target_max_attention_window: list[int] | None = None,
    max_seq_len: int = _MAX_SEQ_LEN,
    spec_config: object | None = None,
    is_disagg: bool = False,
    enable_block_reuse: bool = True,
    mapping: Mapping | None = None,
) -> KvCacheCreator:
    creator = object.__new__(KvCacheCreator)
    creator._is_kv_cache_manager_v2 = True
    creator._is_disagg = is_disagg
    creator._kv_cache_manager_cls = manager_cls
    creator._mapping = mapping if mapping is not None else Mapping(world_size=4, tp_size=4, rank=0)
    creator._speculative_config = (
        spec_config if spec_config is not None else _make_dspark_spec_config()
    )
    creator._max_seq_len = max_seq_len
    creator._unification_max_seq_len = max_seq_len
    creator._max_batch_size = 32
    creator._kv_cache_config = KvCacheConfig(
        enable_block_reuse=enable_block_reuse,
        max_attention_window=target_max_attention_window,
        use_kv_cache_manager_v2=True,
    )
    creator._draft_config = (
        SimpleNamespace(pretrained_config=draft_pretrained, mapping=creator._mapping)
        if draft_pretrained is not None
        else None
    )
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=(
                    target_pretrained if target_pretrained is not None else PretrainedConfig()
                )
            )
        )
    )
    return creator


class _CustomNoJointReuseManager(KVCacheManagerV2):
    _supports_joint_draft_kv_reuse = False


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_disagg", [False, True], ids=["agg", "disagg"])
@pytest.mark.parametrize(
    "manager_cls",
    [
        pytest.param(MistralLarge4CacheManager, id="ml4_base"),
        pytest.param(MistralLarge4PerfCacheManager, id="ml4_perf"),
        pytest.param(_CustomNoJointReuseManager, id="custom_opt_out"),
    ],
)
@pytest.mark.parametrize("lookahead", [0, 1], ids=["dspark_lookahead0", "eagle_lookahead1"])
def test_joint_reuse_hook_opts_out_per_manager_class(
    monkeypatch, manager_cls, lookahead, is_disagg
):
    """Managers declaring _supports_joint_draft_kv_reuse = False opt out of joint reuse."""
    assert getattr(manager_cls, "_supports_joint_draft_kv_reuse", True) is False
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.draft_prompt_lookahead",
        lambda _cfg: lookahead,
    )
    creator = _make_creator(
        draft_pretrained=PretrainedConfig(num_hidden_layers=3, sliding_window=_SWA_WINDOW),
        manager_cls=manager_cls,
        is_disagg=is_disagg,
    )
    assert creator._joint_reuse_supported() is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_disagg", [False, True], ids=["agg", "disagg"])
@pytest.mark.parametrize(
    "manager_cls,target_pretrained,target_windows",
    [
        pytest.param(KVCacheManagerV2, PretrainedConfig(), None, id="v2_full_target"),
        pytest.param(
            KVCacheManagerV2,
            PretrainedConfig(num_hidden_layers=4, sliding_window=4096),
            None,
            id="v2_uniform_swa_max_attention_window_none",
        ),
        pytest.param(
            KVCacheManagerV2,
            PretrainedConfig(num_hidden_layers=4, sliding_window=4096),
            [4096],
            id="v2_uniform_swa_explicit_window",
        ),
        pytest.param(DSACacheManagerV2, PretrainedConfig(), None, id="dsa_untouched"),
        pytest.param(
            MiniMaxM3KVCacheManagerV2, PretrainedConfig(), None, id="minimax_m3_untouched"
        ),
        pytest.param(
            MambaHybridCacheManagerV2, PretrainedConfig(), None, id="mamba_hybrid_untouched"
        ),
    ],
)
def test_joint_reuse_untouched_for_other_managers_and_uniform_swa_targets(
    manager_cls, target_pretrained, target_windows, is_disagg
):
    """Other KV cache managers and uniform-SWA targets with max_attention_window=None keep pairing."""
    assert getattr(manager_cls, "_supports_joint_draft_kv_reuse", True) is True
    creator = _make_creator(
        draft_pretrained=PretrainedConfig(num_hidden_layers=3, sliding_window=_SWA_WINDOW),
        manager_cls=manager_cls,
        target_pretrained=target_pretrained,
        target_max_attention_window=target_windows,
        is_disagg=is_disagg,
    )
    assert creator._joint_reuse_supported() is True


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_disagg,enable_block_reuse",
    [
        pytest.param(False, True, id="agg_reuse_on"),
        pytest.param(False, False, id="agg_reuse_off"),
        pytest.param(True, False, id="disagg_reuse_off"),
        pytest.param(True, True, id="disagg_reuse_on"),
    ],
)
def test_swa_draft_budget_split_reclaims_gpu_and_host_capacity(is_disagg, enable_block_reuse):
    """Setting sliding_window=2048 moves DSpark draft KV to fixed ~0.29 GiB GPU / 0 B host."""
    spec_config = _make_dspark_spec_config()
    draft_pretrained = PretrainedConfig(
        num_hidden_layers=3,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        intermediate_size=16384,
        vocab_size=131072,
        max_position_embeddings=_MAX_SEQ_LEN,
        sliding_window=_SWA_WINDOW,
        torch_dtype=torch.bfloat16,
    )
    mapping = Mapping(world_size=4, tp_size=4, rank=0, enable_attention_dp=True)
    draft_model_config = ModelConfig(pretrained_config=draft_pretrained, mapping=mapping)
    base_kv_cfg = KvCacheConfig(enable_block_reuse=enable_block_reuse, use_kv_cache_manager_v2=True)

    creator = _make_creator(
        draft_pretrained=draft_pretrained,
        is_disagg=is_disagg,
        enable_block_reuse=enable_block_reuse,
    )
    draft_windows = _derive_draft_max_attention_window(
        base_kv_cfg, draft_pretrained, _MAX_SEQ_LEN, num_draft_layers=3
    )
    assert draft_windows == [_SWA_WINDOW]
    assert creator._get_draft_max_attention_window(_MAX_SEQ_LEN, base_kv_cfg) == [_SWA_WINDOW]

    draft_kv_cfg = base_kv_cfg.model_copy(update={"max_attention_window": draft_windows})
    draft_slope, draft_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        num_layers=3,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=32,
        max_num_tokens=16384,
        spec_config=spec_config,
        is_draft=True,
    )
    assert draft_slope == 0
    assert int(0.15 * _GIB) < draft_fixed < int(0.4 * _GIB)

    target_cost = CacheCost(slope=47_136, intercept=0)
    draft_cost = CacheCost(slope=draft_slope, intercept=draft_fixed)

    total_gpu = int(93.83 * _GIB)
    gpu_shares = creator._compute_draft_budget_shares(total_gpu, target_cost, draft_cost)
    assert gpu_shares is not None
    target_gpu, draft_gpu = gpu_shares
    assert draft_gpu == draft_fixed
    assert draft_gpu < int(0.4 * _GIB)
    assert target_gpu > int(93.4 * _GIB)

    total_host = 160 * _GIB
    host_shares = creator._compute_draft_budget_shares(
        total_host, CacheCost(slope=target_cost.slope), CacheCost(slope=draft_cost.slope)
    )
    assert host_shares == (total_host, 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "module,cls_name,core_attr,hooks_attr",
    [
        pytest.param(
            sm103_tp_modeling,
            "ModelingV2MistralLarge4Nvfp4Sm103Tp",
            "MistralLarge4TpModelingV2",
            "build_tp_runtime_hooks",
            id="sm_103__tp",
        ),
        pytest.param(
            sm103_tep_modeling,
            "ModelingV2MistralLarge4Nvfp4Sm103Tep",
            "MistralLarge4TepModelingV2",
            "build_tep_runtime_hooks",
            id="sm_103__tep",
        ),
        pytest.param(
            sm103_dep_modeling,
            "ModelingV2MistralLarge4Nvfp4Sm103Dep",
            "MistralLarge4DepModelingV2",
            "build_dep_runtime_hooks",
            id="sm_103__dep",
        ),
        pytest.param(
            sm107_tp_modeling,
            "ModelingV2MistralLarge4Nvfp4Sm107Tp",
            "MistralLarge4TpModelingV2",
            "build_tp_runtime_hooks",
            id="sm_107__tp",
        ),
        pytest.param(
            sm107_tep_modeling,
            "ModelingV2MistralLarge4Nvfp4Sm107Tep",
            "MistralLarge4TepModelingV2",
            "build_tep_runtime_hooks",
            id="sm_107__tep",
        ),
        pytest.param(
            sm107_dep_modeling,
            "ModelingV2MistralLarge4Nvfp4Sm107Dep",
            "MistralLarge4DepModelingV2",
            "build_dep_runtime_hooks",
            id="sm_107__dep",
        ),
    ],
)
def test_all_ml4_targets_propagate_ragged_attention_sliding_window_to_draft_cfg(
    monkeypatch, module, cls_name, core_attr, hooks_attr
):
    """All 6 Mistral Large 4 targets (sm_103 and sm_107) stamp sliding_window=2048 on draft_cfg."""
    cls = getattr(module, cls_name)

    def _fake_decoder_init(self, model, *, config, hidden_size, vocab_size):
        torch.nn.Module.__init__(self)
        self.model = model
        self.model_config = config
        self.epilogue = []

    class _DummyWorker:
        def __init__(self, *args, **kwargs):
            pass

        def set_target_model(self, _target):
            pass

        def set_draft_model(self, _draft):
            pass

    monkeypatch.setattr(module.DecoderModelForCausalLM, "__init__", _fake_decoder_init)
    monkeypatch.setattr(module, core_attr, lambda _mc: SimpleNamespace())
    monkeypatch.setattr(module, hooks_attr, lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(module, "DraftModel", lambda shell, draft_cfg, **kw: SimpleNamespace())
    monkeypatch.setattr(module, "MistralLarge4DSparkWorker", _DummyWorker)

    cfg = PretrainedConfig(
        num_hidden_layers=72,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        intermediate_size=16384,
        vocab_size=131072,
        max_position_embeddings=_MAX_SEQ_LEN,
        softmax_tanh_gating=30.0,
    )
    mapping = Mapping(
        world_size=4,
        tp_size=4,
        rank=0,
        enable_attention_dp=(cls_name.endswith("Dep")),
    )
    model_config = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        spec_config=_make_dspark_spec_config(),
    )
    shell = cls(model_config)
    assert shell.draft_config is not None
    assert shell.draft_config.pretrained_config.sliding_window == _SWA_WINDOW
    assert MistralLarge4CacheManager._supports_joint_draft_kv_reuse is False


def _redirect_cuda_allocs_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect CUDA tensor factory calls to CPU so _lazy_init_ctx_buffers runs on CPU-only CI."""

    def _wrap(fn):
        def _inner(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return fn(*args, **kwargs)

        return _inner

    for name in ("zeros", "tensor", "full", "arange"):
        monkeypatch.setattr(torch, name, _wrap(getattr(torch, name)))
    monkeypatch.setattr("tensorrt_llm._torch.speculative.dflash.prefer_pinned", lambda: False)


def _make_disagg_swa_draft_fixture(*, trail_tokens: int):
    num_layers, nkv, hd, kv_factor = 3, 1, 512, 1
    layer_bufs = [
        torch.zeros((4, kv_factor, nkv, _PAGE_SIZE, hd), dtype=torch.bfloat16)
        for _ in range(num_layers)
    ]
    draft_mgr = SimpleNamespace(
        is_disagg=True,
        enable_joint_kv_cache_reuse=False,
        max_seq_len=_MAX_SEQ_LEN,
        max_attention_window_vec=[_SWA_WINDOW] * num_layers,
        draft_slot_trail_tokens=trail_tokens,
        kv_cache_pool_mapping=torch.zeros((num_layers, 2), dtype=torch.int32),
        layer_offsets={layer_id: layer_id for layer_id in range(num_layers)},
        kv_factor=kv_factor,
        max_blocks_per_seq=66,
        get_buffers=lambda layer_id, kv_layout="HND": layer_bufs[layer_id],
    )
    draft_model = SimpleNamespace(
        config=PretrainedConfig(
            num_hidden_layers=num_layers,
            max_position_embeddings=_MAX_SEQ_LEN,
            sliding_window=_SWA_WINDOW,
        ),
        dflash_attention_backend="VANILLA",
        _uses_worker_attention_backend=False,
        _paged_ctx_cache=True,
        _kv_factor=kv_factor,
        _num_attn_layers=num_layers,
        _num_heads=64,
        _num_kv_heads=nkv,
        _head_dim=hd,
        _uses_lilicorr=False,
        shift_label=True,
        block_size=4,
        _build_fused_kv_buffers=lambda: None,
    )
    target_mgr = SimpleNamespace(max_seq_len=_MAX_SEQ_LEN, enable_block_reuse=False)
    attn_metadata = SimpleNamespace(
        kv_cache_manager=target_mgr,
        draft_kv_cache_block_offsets=torch.zeros((1, 2, 2, 66), dtype=torch.int32),
    )
    spec_metadata = SimpleNamespace(num_seq_slots=4)
    return draft_model, spec_metadata, attn_metadata, draft_mgr


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "worker_cls",
    [
        pytest.param(DFlashWorker, id="dflash_worker"),
        pytest.param(MistralLarge4DSparkWorker, id="ml4_dspark_worker"),
    ],
)
@pytest.mark.parametrize(
    "trail_tokens,position,expected",
    [
        pytest.param(_PAGE_SIZE, 4096, (4096, 128), id="trail32_aligned_pos4096"),
        pytest.param(_PAGE_SIZE, 4109, (4096, 128), id="trail32_unaligned_pos4109"),
        pytest.param(0, 4096, (4096, 128), id="trail0_aligned_pos4096"),
        pytest.param(0, 4109, (4109, 129), id="trail0_unaligned_pos4109"),
    ],
)
def test_disagg_dflash_worker_lazy_init_and_seed_generation_slot_with_swa_2048(
    monkeypatch, worker_cls, trail_tokens, position, expected
):
    """Disagg GEN worker binds SWA=2048 draft pool and seeds position=4096 / >2048 safely."""
    _redirect_cuda_allocs_to_cpu(monkeypatch)
    spec_config = _make_dspark_spec_config()
    assert (
        _draft_slot_trail_tokens(spec_config, is_draft=True, tokens_per_block=_PAGE_SIZE)
        == _PAGE_SIZE
    )

    worker = worker_cls(spec_config, Mapping(world_size=4, tp_size=4, rank=0))
    draft_model, spec_metadata, attn_metadata, draft_mgr = _make_disagg_swa_draft_fixture(
        trail_tokens=trail_tokens
    )
    worker._lazy_init_ctx_buffers(
        draft_model,
        spec_metadata,
        attn_metadata,
        draft_kv_cache_manager=draft_mgr,
    )

    assert worker._ctx_buf_inited is True
    assert worker._ctx_block_tables is not None
    assert worker._ctx_reuse_addressable is False
    assert worker._ctx_pool_windowed is True
    assert worker._ctx_pool_trail == trail_tokens
    assert worker._ctx_seed_page_aligned is (trail_tokens >= _PAGE_SIZE)

    updates, bases = {}, {}
    worker._seed_generation_slot(0, position, updates, bases)
    assert (updates[0], bases.get(0)) == expected


@pytest.mark.cpu_only
def test_disagg_non_rebased_worker_rejects_windowed_draft_pool(monkeypatch):
    """A non-rebased worker still refuses is_disagg=True with a sliding_window=2048 draft pool."""
    _redirect_cuda_allocs_to_cpu(monkeypatch)
    spec_config = _make_dspark_spec_config()
    worker = DFlashWorker(spec_config, Mapping(world_size=4, tp_size=4, rank=0))
    worker._ctx_reads_rebased_view = False
    draft_model, spec_metadata, attn_metadata, draft_mgr = _make_disagg_swa_draft_fixture(
        trail_tokens=_PAGE_SIZE
    )

    with pytest.raises(ValueError, match="numbers drafter slots from 0"):
        worker._lazy_init_ctx_buffers(
            draft_model,
            spec_metadata,
            attn_metadata,
            draft_kv_cache_manager=draft_mgr,
        )


def _make_ml4_draft_pretrained() -> PretrainedConfig:
    return PretrainedConfig(
        num_hidden_layers=3,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        intermediate_size=16384,
        vocab_size=131072,
        max_position_embeddings=_MAX_SEQ_LEN,
        sliding_window=_SWA_WINDOW,
        torch_dtype=torch.bfloat16,
    )


def _make_stub_draft_v2_manager(
    *,
    is_draft: bool = True,
    mirror_uses_draft_view: bool = False,
    can_publish_block_reuse: bool = False,
    enable_block_reuse: bool = True,
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = is_draft
    manager.enable_joint_kv_cache_reuse = can_publish_block_reuse and is_draft
    manager._mirror_uses_draft_view = mirror_uses_draft_view
    manager._can_publish_block_reuse = can_publish_block_reuse
    manager._is_dflash_draft = is_draft and not mirror_uses_draft_view
    manager.enable_block_reuse = enable_block_reuse
    manager.block_reuse_policy = BlockReusePolicy.PER_CONVERSATION
    manager._commit_branch_snapshots = False
    manager.conversation_manager = None
    manager.kv_cache_type = CacheType.SELFKONLY
    manager.kv_cache_map = {}
    manager._pending_alignment_forfeits = {}
    manager.num_extra_kv_tokens = 2
    manager._shared_draft_block_width = 0
    manager._after_shrink = Mock()
    manager._resume_and_restore = Mock(return_value=True)
    manager._draft_pool_diagnostic = Mock(return_value=" [draft pool: mock]")
    manager.try_commit_blocks = Mock()
    return manager


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "enable_joint_reuse,mirror_uses_draft_view,expect_called",
    [
        pytest.param(False, False, True, id="unpaired_external_drafter"),
        pytest.param(False, True, False, id="unpaired_draft_view_drafter"),
        pytest.param(True, True, True, id="paired_joint_reuse"),
    ],
)
def test_update_v2_context_resources_advances_unpaired_external_draft_history(
    enable_joint_reuse: bool,
    mirror_uses_draft_view: bool,
    expect_called: bool,
):
    """Unpaired external one-model drafts advance SWA context history without committing blocks."""
    target_mgr = Mock(spec=KVCacheManagerV2)
    draft_mgr = _make_stub_draft_v2_manager(
        mirror_uses_draft_view=mirror_uses_draft_view,
        can_publish_block_reuse=enable_joint_reuse,
    )
    kv_cache = Mock(is_active=True, capacity=21922, history_length=5632)
    kv_cache.resize.return_value = True
    draft_mgr.kv_cache_map[1908] = kv_cache

    req = SimpleNamespace(
        py_request_id=1908,
        context_current_position=21920,
        context_remaining_length=16288,
        is_dummy_request=False,
        expect_snapshot_points=(),
    )
    batch = SimpleNamespace(context_requests=[req], generation_requests=[])
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = None
    executor = SimpleNamespace(
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        enable_joint_kv_cache_reuse=enable_joint_reuse,
        resource_manager=resource_manager,
    )

    PyExecutor._update_v2_context_resources(executor, batch)

    target_mgr.update_context_resources.assert_called_once_with(batch)
    if expect_called:
        kv_cache.resize.assert_called_once_with(None, 21920, complete_optional_recovery=True)
    else:
        kv_cache.resize.assert_not_called()
    draft_mgr.try_commit_blocks.assert_not_called()


@pytest.mark.cpu_only
def test_update_v2_context_resources_skips_mock_draft_without_view_attr():
    """Unpaired draft mocks lacking _mirror_uses_draft_view are skipped without AttributeError."""
    target_mgr = Mock(spec=KVCacheManagerV2)
    draft_mgr = Mock(spec=KVCacheManagerV2)
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = None
    executor = SimpleNamespace(
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        enable_joint_kv_cache_reuse=False,
        resource_manager=resource_manager,
    )
    batch = SimpleNamespace(context_requests=[], generation_requests=[])

    PyExecutor._update_v2_context_resources(executor, batch)

    target_mgr.update_context_resources.assert_called_once_with(batch)
    draft_mgr.update_context_resources.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "position,capacity,history_length,expected_history",
    [
        pytest.param(5632, 21922, 5632, None, id="monotonic_equal_skips"),
        pytest.param(4096, 21922, 5632, None, id="monotonic_behind_skips"),
        pytest.param(25000, 21922, 5632, 21922, id="exceeds_capacity_clamps"),
        pytest.param(21920, 21922, 5632, 21920, id="in_range_advances"),
    ],
)
def test_unpaired_draft_update_context_resources_guards_history_bounds(
    position: int,
    capacity: int,
    history_length: int,
    expected_history: int | None,
):
    """Unpaired draft context history updates stay monotonic and never exceed capacity."""
    draft_mgr = _make_stub_draft_v2_manager(
        mirror_uses_draft_view=False,
        can_publish_block_reuse=False,
    )
    kv_cache = Mock(is_active=True, capacity=capacity, history_length=history_length)
    kv_cache.resize.return_value = True
    draft_mgr.kv_cache_map[7] = kv_cache

    req = SimpleNamespace(
        py_request_id=7,
        context_current_position=position,
        context_remaining_length=0,
        is_dummy_request=False,
        expect_snapshot_points=(),
    )
    draft_mgr.update_context_resources(SimpleNamespace(context_requests=[req]))

    if expected_history is None:
        kv_cache.resize.assert_not_called()
    else:
        kv_cache.resize.assert_called_once_with(
            None, expected_history, complete_optional_recovery=True
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "history_length,resize_results,expected_calls,should_raise",
    [
        pytest.param(
            5632,
            [False, True, True],
            [call(38210, 21920), call(None, 21920), call(38210, 21920)],
            False,
            id="req1908_shrink_then_grow_recovers",
        ),
        pytest.param(
            5632,
            [True],
            [call(38210, 21920)],
            False,
            id="happy_path_single_call",
        ),
        pytest.param(
            21920,
            [False],
            [call(38210, 21920)],
            True,
            id="unchanged_history_raises_without_retry",
        ),
        pytest.param(
            5632,
            [False, True, False],
            [call(38210, 21920), call(None, 21920), call(38210, 21920)],
            True,
            id="retry_still_fails_raises_diagnostic",
        ),
    ],
)
def test_prepare_draft_resources_shrinks_before_grow_when_combined_resize_fails(
    history_length: int,
    resize_results: list[bool],
    expected_calls: list,
    should_raise: bool,
):
    """When combined resize(cap, hist) fails with stale blocks, fallback shrinks before growing."""
    req = LlmRequest(
        request_id=1908,
        max_new_tokens=4,
        input_tokens=[0] * 50000,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        draft_tokens=[1, 2, 3],
    )
    req.state = LlmRequestState.CONTEXT_INIT
    req.context_current_position = 21920
    req.context_chunk_size = 16288

    kv_cache = Mock(is_active=True, capacity=21922, history_length=history_length)
    kv_cache.resize.side_effect = resize_results
    draft_mgr = _make_stub_draft_v2_manager(mirror_uses_draft_view=False)
    draft_mgr.kv_cache_map[req.py_request_id] = kv_cache

    batch = ScheduledRequests()
    batch.context_requests_chunking.append(req)

    if should_raise:
        with pytest.raises(RuntimeError, match="Draft KV cache context resize failed"):
            draft_mgr._prepare_draft_resources(batch)
    else:
        draft_mgr._prepare_draft_resources(batch)

    assert kv_cache.resize.call_args_list == expected_calls


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mbs,mnt,is_disagg,disable_overlap_scheduler,expected_max_adm",
    [
        pytest.param(32, 16384, False, False, 64, id="agg_dep4_mbs32"),
        pytest.param(20, 16384, False, False, 40, id="agg_tp4_mbs20"),
        pytest.param(8, 16384, False, False, 16, id="agg_tp8_mbs8"),
        pytest.param(32, 256, True, False, 64, id="disagg_gen_mbs32"),
        pytest.param(64, 256, True, False, 128, id="disagg_gen_mbs64"),
    ],
)
def test_swa_draft_budget_covers_max_admissible_sequences_across_agg_and_disagg(
    monkeypatch,
    mbs: int,
    mnt: int,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    expected_max_adm: int,
):
    """GPU budget split sizes SWA draft pools for _max_admissible_sequences + dummy/rounding."""
    spec_config = _make_dspark_spec_config()
    draft_pretrained = _make_ml4_draft_pretrained()
    mapping = Mapping(world_size=4, tp_size=4, rank=0, enable_attention_dp=not is_disagg)
    draft_model_config = ModelConfig(pretrained_config=draft_pretrained, mapping=mapping)
    base_kv_cfg = KvCacheConfig(
        enable_block_reuse=not is_disagg,
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=int(95 * _GIB),
        host_cache_size=160 * _GIB,
    )

    creator = _make_creator(
        draft_pretrained=draft_pretrained,
        is_disagg=is_disagg,
        enable_block_reuse=not is_disagg,
        mapping=mapping,
    )
    creator._mapping = mapping
    creator._max_batch_size = mbs
    creator._max_num_tokens = mnt
    creator._tokens_per_block = _PAGE_SIZE
    creator._gen_preemption_headroom = 0
    creator._disable_overlap_scheduler = disable_overlap_scheduler
    creator._cache_transceiver_config = None
    creator._kv_cache_config = base_kv_cfg
    creator._should_create_separate_draft_kv_cache = lambda: True
    creator._get_draft_kv_model_config = lambda: draft_model_config
    creator._get_draft_tokens_per_block = lambda: _PAGE_SIZE
    creator._get_num_draft_layers = lambda: 3
    creator._validate_or_fallback_kv_cache_manager_v2 = lambda cls, *a, **kw: cls
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
        lambda *a, **kw: KVCacheManagerV2,
    )
    original_per_mgr = KvCacheCreator._per_manager_cache_cost

    def _per_mgr(self, manager_cls, model_config, kv_cache_config=None, *, is_draft=False, **kw):
        if not is_draft:
            return CacheCost(slope=47_136, intercept=0)
        return original_per_mgr(
            self,
            manager_cls,
            model_config,
            kv_cache_config,
            is_draft=True,
            **kw,
        )

    monkeypatch.setattr(KvCacheCreator, "_per_manager_cache_cost", _per_mgr)

    target_gpu_cfg, draft_gpu_cfg = creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert draft_gpu_cfg is not None
    draft_gpu = draft_gpu_cfg.max_gpu_total_bytes
    assert target_gpu_cfg.max_gpu_total_bytes + draft_gpu == base_kv_cfg.max_gpu_total_bytes

    _, draft_host_cfg = creator._split_kv_cache_budget_for_draft("host_cache_size")
    assert draft_host_cfg is not None
    assert draft_host_cfg.host_cache_size == 0

    draft_kv_cfg = base_kv_cfg.model_copy(update={"max_attention_window": [_SWA_WINDOW]})
    draft_slope, direct_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        num_layers=3,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=mbs,
        max_num_tokens=mnt,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
        use_max_admissible_sequences=True,
    )
    assert draft_slope == 0
    assert draft_gpu == direct_fixed
    assert draft_gpu < _GIB

    pool_bytes = math.ceil(draft_gpu / _POOL_GRANULARITY) * _POOL_GRANULARITY
    pool_slots = pool_bytes // _DRAFT_SLOT_BYTES
    resume_cap = int(pool_slots * float(np.float32(0.95)))
    chunk_slots = math.ceil(mnt / _PAGE_SIZE)
    required_slots = expected_max_adm * 67 + chunk_slots + min(mbs, chunk_slots) + 1
    assert resume_cap >= required_slots

    legacy_slope, legacy_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        num_layers=3,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=mbs,
        max_num_tokens=mnt,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
    )
    assert legacy_slope == 0
    assert legacy_fixed < draft_gpu


def _build_cpp_swa_draft_manager(
    *,
    mbs: int,
    mnt: int,
    is_disagg: bool,
) -> tuple[KVCacheManagerV2, int]:
    spec_config = _make_dspark_spec_config()
    draft_pretrained = _make_ml4_draft_pretrained()
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    draft_model_config = ModelConfig(pretrained_config=draft_pretrained, mapping=mapping)
    base_kv_cfg = KvCacheConfig(
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
        max_attention_window=[_SWA_WINDOW, _SWA_WINDOW, _SWA_WINDOW],
        host_cache_size=0,
    )
    draft_slope, draft_gpu = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        num_layers=3,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=base_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=mbs,
        max_num_tokens=mnt,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=is_disagg,
        disable_overlap_scheduler=False,
        use_max_admissible_sequences=True,
    )
    assert draft_slope == 0
    manager = KVCacheManagerV2(
        base_kv_cfg.model_copy(update={"max_gpu_total_bytes": draft_gpu}),
        CacheType.SELFKONLY,
        num_layers=3,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=_PAGE_SIZE,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=mbs,
        max_num_tokens=mnt,
        mapping=mapping,
        dtype=DataType.BF16,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=is_disagg,
        disable_overlap_scheduler=False,
    )
    return manager, draft_gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for C++ KVCacheManagerV2")
def test_cpp_v2_swa_draft_pool_agg_stress_32_active_32_retiring_16k_chunk():
    """Real C++ SWA draft pool survives 32 active + 31 retiring + dummy + 16k chunks & Fix 2."""
    mbs, mnt = 32, 16384
    manager, draft_gpu = _build_cpp_swa_draft_manager(mbs=mbs, mnt=mnt, is_disagg=False)
    assert draft_gpu < int(0.6 * _GIB)

    def _live_pages(kv_cache) -> int:
        return len(kv_cache.get_aggregated_page_indices(0, valid_only=True))

    requests: list[LlmRequest] = []
    dummy = None
    try:
        dummy = LlmRequest(
            request_id=999_999,
            max_new_tokens=1,
            input_tokens=[0] * 4,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            draft_tokens=[1, 2, 3],
        )
        dummy.state = LlmRequestState.CONTEXT_INIT
        dummy.context_current_position = 0
        dummy.context_chunk_size = 4
        batch = ScheduledRequests()
        batch.context_requests_last_chunk.append(dummy)
        manager._prepare_draft_resources(batch)

        # Fill 32 active + 31 retiring generation caches (63 total, each holding a full SWA window).
        for idx in range(63):
            req = LlmRequest(
                request_id=100 + idx,
                max_new_tokens=4,
                input_tokens=[0] * 40_000,
                sampling_config=SamplingConfig(1),
                is_streaming=False,
                draft_tokens=[1, 2, 3],
            )
            req.state = LlmRequestState.DISAGG_GENERATION_INIT
            requests.append(req)
            req_batch = ScheduledRequests()
            req_batch.context_requests_last_chunk.append(req)
            manager._prepare_draft_resources(req_batch)
            assert _live_pages(manager.kv_cache_map[req.py_request_id]) <= 67

        # Multi-chunk 65,536-token prefill in the 64th admissible slot (full 65/65 IndexMapper).
        chunk_req = LlmRequest(
            request_id=1908,
            max_new_tokens=4,
            input_tokens=[0] * 65_536,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            draft_tokens=[1, 2, 3],
        )
        requests.append(chunk_req)
        chunk_req.state = LlmRequestState.CONTEXT_INIT
        for pos in (0, 16384, 32768):
            chunk_req.context_current_position = pos
            chunk_req.context_chunk_size = 16384
            chunk_batch = ScheduledRequests()
            chunk_batch.context_requests_chunking.append(chunk_req)
            manager._prepare_draft_resources(chunk_batch)
            chunk_req.context_current_position = pos + 16384
            if pos < 32768:
                manager.update_context_resources(chunk_batch)
                assert manager.kv_cache_map[1908].history_length == pos + 16384
                assert _live_pages(manager.kv_cache_map[1908]) <= 67

        # After skipping update_context_resources on chunk 32768->49152, 1908 pins ~575 slots
        # while <512 free slots remain; Fix 2 shrink-before-grow must still succeed cleanly.
        assert _live_pages(manager.kv_cache_map[1908]) > 500
        chunk_req.context_current_position = 49152
        chunk_req.context_chunk_size = 16384
        last_batch = ScheduledRequests()
        last_batch.context_requests_last_chunk.append(chunk_req)
        manager._prepare_draft_resources(last_batch)
        chunk_req.context_current_position = 65536
        manager.update_context_resources(last_batch)
        assert manager.kv_cache_map[1908].history_length == 65536
        assert _live_pages(manager.kv_cache_map[1908]) <= 67
    finally:
        for req in requests:
            manager.free_resources(req)
        if dummy is not None:
            manager.free_resources(dummy)
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for C++ KVCacheManagerV2")
def test_cpp_v2_swa_draft_pool_disagg_gen_stress_64_admitted_requests():
    """Real C++ Disagg-GEN SWA draft pool admits all 64 (2 * mbs) requests + dummy cleanly."""
    mbs, mnt = 32, 256
    manager, draft_gpu = _build_cpp_swa_draft_manager(mbs=mbs, mnt=mnt, is_disagg=True)
    assert draft_gpu < int(0.6 * _GIB)

    requests: list[LlmRequest] = []
    dummy = None
    try:
        dummy = LlmRequest(
            request_id=999_998,
            max_new_tokens=1,
            input_tokens=[0] * 4,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            draft_tokens=[1, 2, 3],
        )
        dummy.state = LlmRequestState.CONTEXT_INIT
        dummy.context_current_position = 0
        dummy.context_chunk_size = 4
        dummy_batch = ScheduledRequests()
        dummy_batch.context_requests_last_chunk.append(dummy)
        manager._prepare_draft_resources(dummy_batch)

        for idx in range(2 * mbs):
            req = LlmRequest(
                request_id=1000 + idx,
                max_new_tokens=4,
                input_tokens=[0] * 100_000,
                sampling_config=SamplingConfig(1),
                is_streaming=False,
                draft_tokens=[1, 2, 3],
            )
            req.state = LlmRequestState.DISAGG_GENERATION_INIT
            requests.append(req)
            batch = ScheduledRequests()
            batch.context_requests_last_chunk.append(req)
            manager._prepare_draft_resources(batch)
            manager.update_context_resources(batch)
            kv_cache = manager.kv_cache_map[req.py_request_id]
            assert kv_cache.history_length == 100_000
            assert len(kv_cache.get_aggregated_page_indices(0, valid_only=True)) <= 67
    finally:
        for req in requests:
            manager.free_resources(req)
        if dummy is not None:
            manager.free_resources(dummy)
        manager.shutdown()
