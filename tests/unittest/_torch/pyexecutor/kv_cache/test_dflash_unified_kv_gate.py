# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Selection of the unified target+DFlash KV cache layout."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import click
import pytest
import torch
import yaml

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
    MiniMaxM3KVCacheManagerV2,
)
from tensorrt_llm._torch.model_config import KVCacheLayerSpec
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.quantization import QuantAlgo
from tensorrt_llm.quantization.mode import QuantMode

pytestmark = pytest.mark.cpu_only

_SHARED_DRAFT_KV_ENV = "TRTLLM_DISAGG_SHARED_DRAFT_KV"


@pytest.fixture(autouse=True)
def _shared_draft_kv_allowed(monkeypatch):
    # Exercise layout eligibility with sharing enabled in both serving modes.
    monkeypatch.setenv("TRTLLM_AGG_SHARED_DRAFT_KV", "1")
    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "1")


def _model_config(*, kv_heads, head_dim, kv_quant_algo=None):
    pretrained = SimpleNamespace(
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=32 * head_dim,
        torch_dtype=torch.bfloat16,
    )
    quant_mode = QuantMode.from_quant_algo(kv_cache_quant_algo=kv_quant_algo)
    return SimpleNamespace(
        pretrained_config=pretrained,
        quant_config=SimpleNamespace(quant_mode=quant_mode),
    )


class _V1LikeManager:
    """A non-V2 manager: predates the appended-draft layer specs."""


class _TargetFactorManager(KVCacheManagerV2):
    """A manager outside the hybrid family whose appended draft layers take its kv_factor."""

    appended_draft_layers_use_target_kv_factor = True

    @classmethod
    def accepts_appended_draft_layers(cls) -> bool:
        return True


def _mla_model_config(*, kv_quant_algo=None):
    """An MLA target: one K-only head per rank holding the latent."""
    pretrained = SimpleNamespace(
        num_hidden_layers=2,
        num_attention_heads=32,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hidden_size=8192,
        torch_dtype=torch.bfloat16,
    )
    quant_mode = QuantMode.from_quant_algo(kv_cache_quant_algo=kv_quant_algo)
    return SimpleNamespace(
        pretrained_config=pretrained,
        quant_config=SimpleNamespace(quant_mode=quant_mode),
    )


def _creator(*, is_disagg, target, draft, tp_size=1, draft_windows=None):
    creator = object.__new__(KvCacheCreator)
    creator._speculative_config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(
            is_dflash=lambda: True, is_dspark=lambda: False, is_external_drafter=lambda: True
        ),
        attention_backend="TRTLLM",
        _allow_separate_draft_kv_cache=True,
        draft_len_schedule=None,
    )
    creator._draft_config = draft
    creator._mapping = SimpleNamespace(
        pp_size=1,
        cp_size=1,
        tp_size=tp_size,
        enable_attention_dp=False,
        pp_layers=lambda num_layers: list(range(num_layers)),
    )
    creator._max_seq_len = 4096
    creator._get_draft_max_attention_window = lambda max_seq_len, kv_cache_config: draft_windows
    creator._llm_args = SimpleNamespace(attn_backend="TRTLLM", kv_cache_compression_config=None)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=target, config=target.pretrained_config)
    )
    creator._kv_cache_manager_cls = KVCacheManagerV2
    creator._kv_cache_config = SimpleNamespace(max_attention_window=None)
    creator._tokens_per_block = 32
    creator._unification_max_seq_len = 4096
    creator._is_disagg = is_disagg
    creator._get_draft_kv_model_config = lambda: draft
    return creator


@pytest.mark.parametrize("setting", [None, "0", "1"])
@pytest.mark.parametrize("model_opt_in", [False, True])
def test_aggregated_dflash_cache_policy(monkeypatch, setting, model_opt_in):
    if setting is None:
        monkeypatch.delenv("TRTLLM_AGG_SHARED_DRAFT_KV")
    else:
        monkeypatch.setenv("TRTLLM_AGG_SHARED_DRAFT_KV", setting)
    # Cover the reviewer's mixed FP8/BF16 layout as well as Beam's matched FP8 caches.
    target = _model_config(kv_heads=8, head_dim=128, kv_quant_algo=QuantAlgo.FP8)
    draft = _model_config(
        kv_heads=8, head_dim=128, kv_quant_algo=QuantAlgo.FP8 if model_opt_in else None
    )
    creator = _creator(is_disagg=False, target=target, draft=draft)
    if model_opt_in:
        creator._model_engine.model.supports_draft_kv_transfer = True
        target.pretrained_config.num_hidden_layers = 52
        draft.pretrained_config.num_hidden_layers = 5
        creator._mapping.tp_size = 4
        creator._max_seq_len = creator._unification_max_seq_len = 8192
        draft.pretrained_config.layer_types = ["sliding_attention"] * 5
        draft.pretrained_config.sliding_window = 4096
        # Use the checkpoint's window through the production resolver.
        del creator._get_draft_max_attention_window
    shared = model_opt_in if setting is None else setting == "1"
    creator._sparse_attention_config = None
    creator._speculative_config._use_shared_kv_cache = False
    creator._speculative_config.spec_dec_mode.use_one_engine = lambda: True
    creator._speculative_config.spec_dec_mode.is_sa = lambda: False
    assert creator._should_unify_dflash_kv_cache() is shared
    assert creator._should_create_separate_draft_kv_cache() is (not shared)
    specs = creator._build_unified_dflash_layer_specs(creator._kv_cache_config)
    if shared:
        n_target = target.pretrained_config.num_hidden_layers
        n_draft = draft.pretrained_config.num_hidden_layers
        assert [spec.global_layer_id for spec in specs] == list(range(n_target + n_draft))
        if model_opt_in:
            assert [spec.sliding_window_size for spec in specs[n_target:]] == [4096] * n_draft
        draft_dtype = DataType.FP8 if model_opt_in else DataType.BF16
        assert [spec.dtype for spec in specs] == [DataType.FP8] * n_target + [draft_dtype] * n_draft
    else:
        assert specs == ()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_matching_draft_layout_unifies(is_disagg):
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)

    creator = _creator(is_disagg=is_disagg, target=target, draft=draft)

    assert creator._should_unify_dflash_kv_cache()
    specs = creator._build_unified_dflash_layer_specs(creator._kv_cache_config)
    assert [spec.global_layer_id for spec in specs] == [0, 1, 2, 3]
    assert [spec.dtype for spec in specs] == [DataType.BF16] * 4


def test_aggregated_nvfp4_target_builds_native_buffers_with_bf16_draft() -> None:
    creator = _creator(
        is_disagg=False,
        target=_model_config(kv_heads=8, head_dim=128, kv_quant_algo=QuantAlgo.NVFP4),
        draft=_model_config(kv_heads=8, head_dim=128),
    )
    specs = creator._build_unified_dflash_layer_specs(creator._kv_cache_config)
    assert [spec.dtype for spec in specs] == [DataType.NVFP4] * 2 + [DataType.BF16] * 2

    manager = object.__new__(KVCacheManagerV2)
    manager.max_attention_window_vec = [creator._max_seq_len] * len(specs)
    groups = []
    for i, spec in enumerate(specs):
        layer = manager._explicit_layer_config(i, spec, creator._tokens_per_block)
        groups.append({buffer.role: buffer.coalescing_group for buffer in layer.buffers})
    target_groups = {Role.KEY: 1, Role.VALUE: 1, Role.KEY_BLOCK_SCALE: 2, Role.VALUE_BLOCK_SCALE: 2}
    draft_groups = {Role.KEY: 0, Role.VALUE: 0}
    assert groups == [target_groups, target_groups, draft_groups, draft_groups]


def test_swa_scratch_stays_on_the_target_only(monkeypatch: pytest.MonkeyPatch) -> None:
    layout = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=False, target=layout, draft=layout)
    creator._kv_cache_config = KvCacheConfig(enable_swa_scratch_reuse=True)
    config = creator._kv_cache_config
    assert "enable_swa_scratch_reuse" in creator._private_draft_kv_reason
    assert creator._build_unified_dflash_layer_specs(config) == ()
    draft_config = creator._get_one_model_draft_kv_cache_config(config, creator._max_seq_len)
    assert not draft_config.enable_swa_scratch_reuse
    assert config.enable_swa_scratch_reuse

    creator = _creator(is_disagg=True, target=layout, draft=layout)
    creator._kv_cache_config = config
    for setting in ("auto", "1"):
        monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, setting)
        with pytest.raises(ValueError, match="enable_swa_scratch_reuse"):
            creator._should_unify_dflash_kv_cache()
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    assert not creator._should_unify_dflash_kv_cache()
    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "0")
    assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize(
    "ratio,draft_window,expected",
    [
        ([1.0], 69632, [None] * 4),  # Configured single full-window pool.
        ([0.25, 0.75], 4096, []),  # Beam target only: 512 and full.
        ([0.25, 0.75], 512, [512, None, 512, 512]),  # Draft joins the existing 512 group.
        ([0.25, 0.5, 0.25], 4096, [512, None, 4096, 4096]),  # All three groups have a share.
    ],
)
def test_beam_draft_pool_ratio_across_estimation_and_allocation(
    monkeypatch: pytest.MonkeyPatch,
    ratio: list[float],
    draft_window: int,
    expected: list[int | None],
) -> None:
    target = _model_config(kv_heads=8, head_dim=128)
    target.pretrained_config.layer_types = ["sliding_attention", "full_attention"]
    target.pretrained_config.sliding_window = 512
    creator = _creator(
        is_disagg=False,
        target=target,
        draft=_model_config(kv_heads=8, head_dim=128),
        draft_windows=[draft_window],
    )
    creator._max_seq_len = creator._unification_max_seq_len = 69632
    creator._pool_ratio_in = ratio
    config = creator._kv_cache_config
    for live_ratio in (None, ratio):
        config.pool_ratio = live_ratio
        assert creator._should_unify_dflash_kv_cache() is bool(expected)
        specs = creator._build_unified_dflash_layer_specs(config)
        assert [spec.sliding_window_size for spec in specs] == expected
        assert config.pool_ratio == live_ratio

    if not expected:
        creator = _creator(
            is_disagg=True,
            target=target,
            draft=_model_config(kv_heads=8, head_dim=128),
            draft_windows=[draft_window],
        )
        creator._max_seq_len = creator._unification_max_seq_len = 69632
        creator._pool_ratio_in = ratio
        creator._kv_cache_config.pool_ratio = ratio
        monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "auto")
        with pytest.raises(ValueError, match=r"pool_ratio has 2 entries.*3.*draft"):
            creator._should_unify_dflash_kv_cache()
        monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "0")
        assert not creator._should_unify_dflash_kv_cache()


def _configure_manager_creation(creator, monkeypatch):
    creator._kv_cache_config = KvCacheConfig()
    creator._tokens_per_block = 32
    creator._max_batch_size = 4
    creator._max_num_tokens = 4096
    creator._max_beam_width = 1
    creator._sparse_attention_config = None
    creator._kv_connector_manager = None
    creator._execution_stream = None
    creator._disable_overlap_scheduler = True
    creator._skip_est = True
    creator._llm_args.kv_cache_config = creator._kv_cache_config
    monkeypatch.setattr(creator, "_get_model_kv_cache_manager_cls", lambda *args: KVCacheManagerV2)
    monkeypatch.setattr(creator, "_enable_kv_cache_stats", lambda: False)


@pytest.mark.parametrize(
    "setting, restriction, role, disagg, estimating, shared, warning_reason",
    [
        ("auto", None, "generation", True, False, True, None),
        ("auto", "schedule", "generation", True, False, None, None),
        ("0", "schedule", "generation", True, False, False, "draft_len_schedule is set"),
        (None, "schedule", "generation", True, False, False, "draft_len_schedule is set"),
        ("auto", "schedule_and_pp", "generation", True, False, False, "draft_len_schedule is set"),
        ("auto", "page_size", "generation", True, False, False, "tokens_per_block=128"),
        ("0", None, "gen0", True, False, False, "TRTLLM_DISAGG_SHARED_DRAFT_KV='0'"),
        (None, None, None, True, False, False, "requires opting in"),
        ("auto", "schedule", "context", True, False, None, None),
        ("auto", "schedule", "generation", True, True, None, None),
        ("auto", "schedule", None, False, False, False, None),
        ("1", "schedule", "generation", True, False, None, None),
    ],
)
def test_dflash_private_kv_warning_follows_allocated_layout(
    monkeypatch, setting, restriction, role, disagg, estimating, shared, warning_reason
):
    from tensorrt_llm._torch.pyexecutor import _util

    for key, value in ((_SHARED_DRAFT_KV_ENV, setting), ("TRTLLM_DISAGG_ROLE", role)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    layout = _model_config(kv_heads=8, head_dim=128)
    layout.is_generation = True
    creator = _creator(is_disagg=disagg, target=layout, draft=layout)
    spec = creator._speculative_config
    if restriction == "schedule_and_pp":
        creator._mapping.pp_size = 2
    if restriction in ("schedule", "schedule_and_pp"):
        spec.draft_len_schedule = {4: 2}
    spec.max_draft_len = 2
    spec._use_shared_kv_cache = False
    spec.spec_dec_mode.use_one_engine = lambda: True
    spec.spec_dec_mode.is_sa = lambda: False
    _configure_manager_creation(creator, monkeypatch)
    if restriction == "page_size":
        creator._tokens_per_block = 128
    allocate = Mock(return_value=SimpleNamespace(max_seq_len=4096))
    warn_once = Mock()
    monkeypatch.setattr(_util, "_create_kv_cache_manager", allocate)
    monkeypatch.setattr(_util.logger, "warning_once", warn_once)

    if shared is None:
        error = (
            "requires.*draft_len_schedule"
            if setting == "1"
            else "draft_len_schedule.*TRTLLM_DISAGG_SHARED_DRAFT_KV=0 on both.*TRTLLM_DISAGG_SHARED_DRAFT_KV=1"
        )
        with pytest.raises(ValueError, match=error):
            creator._create_kv_cache_manager(estimating_kv_cache=estimating)
        allocate.assert_not_called()
    else:
        creator._create_kv_cache_manager(estimating_kv_cache=estimating)
        assert (allocate.call_args.kwargs["layer_specs"] is not None) is shared
    if warning_reason is None:
        warn_once.assert_not_called()
    else:
        warn_once.assert_called_once()
        assert warning_reason in warn_once.call_args.args[0]
        assert warn_once.call_args.kwargs["key"] == "dflash_disagg_private_draft_kv"


def test_embedded_csa2_dspark_returns_manager_without_private_dflash_warning(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import _util
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    layout = _model_config(kv_heads=8, head_dim=128)
    layout.is_generation = True
    creator = _creator(is_disagg=True, target=layout, draft=layout)
    _configure_manager_creation(creator, monkeypatch)
    creator._sparse_attention_config = SimpleNamespace(algorithm="csa2")
    creator._is_kv_cache_manager_v2 = True
    creator._speculative_config.spec_dec_mode = SpeculativeDecodingMode.DSPARK
    creator._speculative_config.draft_is_embedded_in_target = True
    creator._speculative_config._use_shared_kv_cache = False
    managed_specs = Mock(return_value=(object(),))
    creator._model_engine.model.draft_model = SimpleNamespace(
        managed_context_layer_specs=managed_specs
    )
    allocate = Mock(return_value=SimpleNamespace(max_seq_len=4096))
    warn_once = Mock()
    monkeypatch.setattr(_util, "_create_kv_cache_manager", allocate)
    monkeypatch.setattr(_util.logger, "warning_once", warn_once)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")

    assert creator._create_kv_cache_manager() is allocate.return_value
    managed_specs.assert_called_once_with(
        layout.pretrained_config.num_hidden_layers, creator._tokens_per_block
    )
    assert allocate.call_args.kwargs["layer_specs"] is managed_specs.return_value
    warn_once.assert_not_called()


@pytest.mark.parametrize("is_disagg", [False, True])
@pytest.mark.parametrize("shift_label, expected_width", [(True, 7), (False, 8)])
def test_dspark_checkpoint_width_reaches_shared_cache_cost_and_construction(
    monkeypatch, is_disagg, shift_label, expected_width
):
    from tensorrt_llm._torch.pyexecutor import _util

    layout = _model_config(kv_heads=8, head_dim=128)
    layout.is_generation = True
    creator = _creator(is_disagg=is_disagg, target=layout, draft=layout)
    creator._speculative_config.spec_dec_mode = SimpleNamespace(
        is_dflash=lambda: False, is_dspark=lambda: True, is_external_drafter=lambda: True
    )
    creator._speculative_config.max_draft_len = 7
    creator._speculative_config.draft_is_embedded_in_target = False
    creator._model_engine.model.draft_model = SimpleNamespace(
        shift_label=shift_label, reads_managed_ctx_pages=lambda tokens_per_block: True
    )
    _configure_manager_creation(creator, monkeypatch)

    class RecordingManager(KVCacheManagerV2):
        get_cache_size_per_token = Mock(return_value=(1, 0))
        get_cache_bytes_per_request = Mock(return_value=1)
        get_cache_quota_per_request = Mock(return_value=1)

    assert creator._should_unify_dflash_kv_cache()
    assert not creator._should_create_separate_draft_kv_cache()
    creator._per_manager_cache_cost(RecordingManager, layout, include_request_cost=True)
    create_manager = Mock(return_value=SimpleNamespace(max_seq_len=4096))
    monkeypatch.setattr(_util, "_create_kv_cache_manager", create_manager)
    creator._create_kv_cache_manager()

    runtime_specs = create_manager.call_args.kwargs["layer_specs"]
    for call in (
        RecordingManager.get_cache_size_per_token,
        RecordingManager.get_cache_bytes_per_request,
        RecordingManager.get_cache_quota_per_request,
        create_manager,
    ):
        assert call.call_count == 1
        assert call.call_args.kwargs["shared_draft_block_width"] == expected_width
        assert call.call_args.kwargs["layer_specs"] == runtime_specs


def test_mismatched_draft_kv_heads_unify_only_in_aggregated_serving() -> None:
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=4, head_dim=128)

    assert _creator(is_disagg=False, target=target, draft=draft)._should_unify_dflash_kv_cache()
    assert not _creator(is_disagg=True, target=target, draft=draft)._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_mismatched_draft_head_dim_unifies(is_disagg: bool) -> None:
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=64)

    assert _creator(is_disagg=is_disagg, target=target, draft=draft)._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_fp8_target_with_bf16_draft_unifies(is_disagg: bool) -> None:
    target = _model_config(kv_heads=8, head_dim=128, kv_quant_algo=QuantAlgo.FP8)
    draft = _model_config(kv_heads=8, head_dim=128)

    creator = _creator(is_disagg=is_disagg, target=target, draft=draft)

    assert creator._should_unify_dflash_kv_cache()
    specs = creator._build_unified_dflash_layer_specs(creator._kv_cache_config)
    assert [spec.dtype for spec in specs] == [DataType.FP8] * 2 + [DataType.BF16] * 2


@pytest.mark.parametrize("is_disagg", [False, True])
def test_non_v2_target_manager_keeps_separate_cache(is_disagg: bool) -> None:
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)

    creator = _creator(is_disagg=is_disagg, target=target, draft=draft)
    creator._kv_cache_manager_cls = _V1LikeManager

    assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize(
    "manager_cls",
    [KVCacheManagerV2, KimiK3HybridCacheManager, _TargetFactorManager],
    ids=["plain_v2", "mamba_hybrid", "declared_target_factor"],
)
@pytest.mark.parametrize("target_is_mla", [True, False])
@pytest.mark.parametrize("is_disagg", [False, True])
def test_mismatched_draft_k_only_keeps_separate_cache(
    is_disagg: bool, target_is_mla: bool, manager_cls: type
) -> None:
    """A k_only mismatch shares only where the storage can hold both shapes.

    The plain manager pages each layer through that layer's kv_factor, so an
    aggregated shared pool holds a K-only target and a drafter's K and V, or
    the other way around; disaggregated serving still keeps separate pools, as
    the transceiver registers one k_only per side. The hybrid manager's
    appended draft layers must match its target cache type, so both mismatch
    directions keep a separate draft KV cache instead of failing the
    appended-layer validation at construction.
    """
    gqa = _model_config(kv_heads=1, head_dim=128)
    if target_is_mla:
        target, draft = _mla_model_config(), gqa
    else:
        target, draft = gqa, _mla_model_config()

    creator = _creator(is_disagg=is_disagg, target=target, draft=draft)
    creator._kv_cache_manager_cls = manager_cls

    assert creator._should_unify_dflash_kv_cache() is (
        manager_cls is KVCacheManagerV2 and not is_disagg
    )


def test_layout_compares_rank_local_heads():
    # 8 target heads and 2 draft heads differ per rank at every TP size; at
    # TP4 the draft is duplicated to 1 head per rank while the target has 2.
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=2, head_dim=128)
    creator = _creator(is_disagg=True, target=target, draft=draft, tp_size=4)

    assert creator._dflash_kv_layout(target, torch.bfloat16)[0] == 2
    assert creator._dflash_kv_layout(draft, torch.bfloat16)[0] == 1
    assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
@pytest.mark.parametrize("attention_dp", [False, True])
def test_attention_dp_changes_the_disagg_layout_decision(is_disagg, attention_dp):
    # At TP4 a 4-head target and a 1-head draft both hold one head per rank, so
    # they transfer together. Under attention DP each rank keeps every head (4
    # and 1), so the layouts differ and disaggregated serving keeps a separate cache.
    target = _model_config(kv_heads=4, head_dim=128)
    draft = _model_config(kv_heads=1, head_dim=128)
    creator = _creator(is_disagg=is_disagg, target=target, draft=draft, tp_size=4)
    creator._mapping.enable_attention_dp = attention_dp

    heads = (
        creator._dflash_kv_layout(target, torch.bfloat16)[0],
        creator._dflash_kv_layout(draft, torch.bfloat16)[0],
    )
    assert heads == ((4, 1) if attention_dp else (1, 1))
    assert creator._should_unify_dflash_kv_cache() == (not (is_disagg and attention_dp))


@pytest.mark.parametrize("is_disagg", [False, True])
@pytest.mark.parametrize("per_layer_side", ["target", "draft"])
def test_per_layer_kv_heads_keep_separate_cache(is_disagg, per_layer_side):
    uniform = _model_config(kv_heads=8, head_dim=128)
    per_layer = _model_config(kv_heads=[8, 4], head_dim=128)
    target, draft = (per_layer, uniform) if per_layer_side == "target" else (uniform, per_layer)

    creator = _creator(is_disagg=is_disagg, target=target, draft=draft)

    assert not creator._should_unify_dflash_kv_cache()
    assert creator._build_unified_dflash_layer_specs(kv_cache_config=None) == ()


class _StopLauncher(Exception):
    pass


def _launch_from_disagg_config(monkeypatch, tmp_path, context_servers, generation_servers):
    """Run the real disaggregated_mpi_worker up to the rank-communicator split.

    ``generation_servers=None`` writes a context-only config (no generation instances).
    """
    from tensorrt_llm.commands import serve

    config = tmp_path / "disagg.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "context_servers": {"num_instances": 1, **context_servers},
                "generation_servers": (
                    {"num_instances": 0}
                    if generation_servers is None
                    else {"num_instances": 1, **generation_servers}
                ),
            }
        )
    )

    def stop(*args, **kwargs):
        raise _StopLauncher

    monkeypatch.setattr(
        serve._command_telemetry, "apply_disaggregated_telemetry_config", lambda *a, **k: None
    )
    monkeypatch.setattr(serve, "set_cuda_device", lambda: None)
    monkeypatch.setattr("tensorrt_llm.llmapi.disagg_utils.split_world_comm", stop)
    monkeypatch.delenv("TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT", raising=False)
    serve.disaggregated_mpi_worker.callback(
        config_file=str(config), log_level="info", telemetry=False
    )


def test_launcher_rejects_dflash_on_generation_worker_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The launcher rejects the variable when only one section sets speculative_config.
    with pytest.raises(click.UsageError, match="both context_servers and generation_servers"):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            context_servers={},
            generation_servers={"speculative_config": {"decoding_type": "DFlash"}},
        )


@pytest.mark.parametrize("is_disagg", [False, True])
def test_embedded_dspark_draft_keeps_its_own_window(is_disagg: bool) -> None:
    """An embedded DSpark draft (DeepSeek-V4) is not a DFlashForCausalLM: the
    gate reports why it keeps its own window instead of calling hooks it lacks."""
    layout = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=is_disagg, target=layout, draft=layout)
    creator._speculative_config.spec_dec_mode = SimpleNamespace(
        is_dflash=lambda: False, is_dspark=lambda: True, is_external_drafter=lambda: False
    )
    creator._speculative_config.draft_is_embedded_in_target = True
    creator._model_engine.model.draft_model = object()

    assert creator._loaded_standalone_dspark_drafter() is None
    assert creator._dflash_unify_blocker() is not None
    assert not creator._should_unify_dflash_kv_cache()
    creator._check_shared_draft_kv_request()


def test_disagg_without_shared_draft_kv_env_keeps_separate_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)

    creator = _creator(is_disagg=True, target=target, draft=draft)
    assert not creator._should_unify_dflash_kv_cache()


def test_dflash_with_different_tp_keeps_separate_cache(monkeypatch, tmp_path):
    spec = {"decoding_type": "DFlash"}
    with pytest.raises(click.UsageError, match="same attention tensor parallelism"):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            context_servers={"tensor_parallel_size": 4, "speculative_config": spec},
            generation_servers={"tensor_parallel_size": 8, "speculative_config": spec},
        )
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=4, head_dim=128)

    for tp_size in (4, 8):
        creator = _creator(is_disagg=True, target=target, draft=draft, tp_size=tp_size)
        assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_draft_layers_with_different_windows_keep_separate_cache(is_disagg):
    layout = _model_config(kv_heads=8, head_dim=128)

    creator = _creator(is_disagg=is_disagg, target=layout, draft=layout, draft_windows=[128, 4096])

    assert not creator._should_unify_dflash_kv_cache()
    assert creator._build_unified_dflash_layer_specs(kv_cache_config=None) == ()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_draft_layers_with_one_window_still_unify(is_disagg):
    layout = _model_config(kv_heads=8, head_dim=128)

    creator = _creator(is_disagg=is_disagg, target=layout, draft=layout, draft_windows=[128, 128])

    assert creator._should_unify_dflash_kv_cache()


def test_shared_cache_requested_with_unsupported_layout_fails_at_startup():
    layout = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=True, target=layout, draft=layout, draft_windows=[128, 4096])

    with pytest.raises(ValueError, match="different attention windows"):
        creator._check_shared_draft_kv_request()


@pytest.mark.parametrize(
    "context_servers,generation_servers,match",
    [
        (
            {"tensor_parallel_size": 4, "enable_attention_dp": True},
            {"tensor_parallel_size": 4, "enable_attention_dp": False},
            "same attention tensor parallelism",
        ),
        (
            {},
            {"context_parallel_size": 8},
            "context_parallel_size 1",
        ),
        (
            {"speculative_config": {"decoding_type": "DFlash", "attention_backend": "VANILLA"}},
            {"speculative_config": {"decoding_type": "DFlash", "attention_backend": "VANILLA"}},
            "attention_backend TRTLLM",
        ),
        (
            {"speculative_config": {"decoding_type": "DFlash"}},
            {"speculative_config": {"decoding_type": "DFlash", "attention_backend": "TRTLLM"}},
            "attention_backend TRTLLM",
        ),
    ],
    ids=[
        "mismatched_attention_dp",
        "helix_generation",
        "vanilla_dflash_backend",
        "default_dflash_backend",
    ],
)
def test_launcher_rejects_shared_cache_for_ineligible_config(
    monkeypatch, tmp_path, context_servers, generation_servers, match
):
    spec = {"decoding_type": "DFlash", "attention_backend": "TRTLLM"}
    context_servers = {"speculative_config": spec, **context_servers}
    generation_servers = {"speculative_config": spec, **generation_servers}

    with pytest.raises(click.UsageError, match=match):
        _launch_from_disagg_config(monkeypatch, tmp_path, context_servers, generation_servers)


@pytest.mark.parametrize("target_backend", ["TRTLLM", "trtllm"])
def test_launcher_accepts_eligible_shared_cache_config(monkeypatch, tmp_path, target_backend):
    config = {
        "speculative_config": {"decoding_type": "DFlash", "attention_backend": "TRTLLM"},
        "enable_attention_dp": True,
        "attn_backend": target_backend,
    }
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(monkeypatch, tmp_path, config, config)
    assert os.environ[_SHARED_DRAFT_KV_ENV] == "1"
    layout = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=True, target=layout, draft=layout)
    creator._llm_args.attn_backend = target_backend
    assert creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("setting", ["", "true", "2"])
def test_invalid_shared_draft_setting_rejected_by_launcher_and_worker(
    monkeypatch, tmp_path, setting
):
    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, setting)
    config = {"speculative_config": {"decoding_type": "DFlash", "attention_backend": "TRTLLM"}}
    error = "TRTLLM_DISAGG_SHARED_DRAFT_KV=.*expected '0', '1', 'auto'"
    with pytest.raises(click.UsageError, match=error):
        _launch_from_disagg_config(monkeypatch, tmp_path, config, config)
    layout = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=True, target=layout, draft=layout)
    with pytest.raises(ValueError, match=error):
        creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("setting", ["0", "1", "auto"])
def test_asymmetric_pipeline_parallelism_respects_shared_draft_setting(
    monkeypatch, tmp_path, setting
):
    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, setting)
    gen = {"speculative_config": {"decoding_type": "DFlash", "attention_backend": "TRTLLM"}}
    ctx = {**gen, "pipeline_parallel_size": 2}
    if setting == "1":
        with pytest.raises(click.UsageError, match="pipeline_parallel_size 1"):
            _launch_from_disagg_config(monkeypatch, tmp_path, ctx, gen)
        assert os.environ[_SHARED_DRAFT_KV_ENV] == "1"
        return
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(monkeypatch, tmp_path, ctx, gen)
    assert os.environ[_SHARED_DRAFT_KV_ENV] == "0"
    layout = _model_config(kv_heads=8, head_dim=128)
    for pp in (2, 1):
        creator = _creator(is_disagg=True, target=layout, draft=layout)
        creator._mapping.pp_size = pp
        assert not creator._should_unify_dflash_kv_cache()


def test_launcher_shares_attention_dp_mla_drafter_across_tp(monkeypatch, tmp_path):
    # Kimi K3 dep16: one-GPU context workers and a DEP16 generation worker hold
    # every KV head per rank, as does a TP1 context worker without attention DP.
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV, raising=False)
    spec = {"decoding_type": "DSpark", "attention_backend": "CUTEDSL"}

    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            {"speculative_config": spec, "tensor_parallel_size": 1, "enable_attention_dp": True},
            {"speculative_config": spec, "tensor_parallel_size": 16, "enable_attention_dp": True},
        )

    assert os.environ[_SHARED_DRAFT_KV_ENV] == "auto"


def test_launcher_shares_the_cutedsl_drafter_with_helix_generation(monkeypatch, tmp_path):
    # Kimi K3 helix8: one-GPU context workers, TP1 x CP8 generation.
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV, raising=False)
    spec = {"decoding_type": "DSpark", "attention_backend": "CUTEDSL"}

    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            {"speculative_config": spec, "enable_attention_dp": True},
            {"speculative_config": spec, "context_parallel_size": 8},
        )

    assert os.environ[_SHARED_DRAFT_KV_ENV] == "auto"


@pytest.mark.parametrize(
    "request_mode,draft_heads,expected_mode",
    [("0", 8, "0"), (None, 4, "auto")],
    ids=["explicit_opt_out", "auto_fallback"],
)
def test_launcher_preserves_opt_out_and_allows_layout_fallback(
    monkeypatch, tmp_path, request_mode, draft_heads, expected_mode
) -> None:
    from tensorrt_llm.commands import serve

    warning = Mock()
    monkeypatch.setattr(serve.logger, "warning_once", warning)
    if request_mode is None:
        monkeypatch.delenv(_SHARED_DRAFT_KV_ENV, raising=False)
    else:
        monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, request_mode)
    config = {"speculative_config": {"decoding_type": "DFlash", "attention_backend": "TRTLLM"}}

    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(monkeypatch, tmp_path, config, config)

    assert os.environ[_SHARED_DRAFT_KV_ENV] == expected_mode
    assert any(
        call.kwargs.get("key") == "shared_draft_kv_launcher_opt_out"
        for call in warning.call_args_list
    ) is (request_mode == "0")
    creator = _creator(
        is_disagg=True,
        target=_model_config(kv_heads=8, head_dim=128),
        draft=_model_config(kv_heads=draft_heads, head_dim=128),
    )
    creator._check_shared_draft_kv_request()
    assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
@pytest.mark.parametrize(
    ("tokens_per_block", "draft_tokens_per_block"),
    [(8, 32), (16, 32), (32, 32), (64, 64), (128, 32)],
)
def test_unification_requires_supported_draft_page_size(
    is_disagg: bool, tokens_per_block: int, draft_tokens_per_block: int
) -> None:
    creator = _creator(
        is_disagg=is_disagg,
        target=_model_config(kv_heads=8, head_dim=128),
        draft=_model_config(kv_heads=8, head_dim=128),
    )
    creator._tokens_per_block = tokens_per_block

    assert creator._should_unify_dflash_kv_cache() is (tokens_per_block in (16, 32, 64))
    assert creator._get_draft_tokens_per_block() == draft_tokens_per_block


@pytest.mark.parametrize("is_disagg", [False, True])
def test_variable_model_geometry_keeps_separate_cache(is_disagg: bool) -> None:
    target = _model_config(kv_heads=8, head_dim=128)
    target.kv_cache_layer_specs = (
        KVCacheLayerSpec(head_dim=128, num_kv_heads=8, num_q_heads=32),
        KVCacheLayerSpec(head_dim=256, num_kv_heads=4, num_q_heads=32),
    )
    draft = _model_config(kv_heads=8, head_dim=128)

    assert not _creator(
        is_disagg=is_disagg, target=target, draft=draft
    )._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_retained_token_mixed_precision_keeps_separate_cache(is_disagg: bool) -> None:
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=is_disagg, target=target, draft=draft)
    creator._kv_cache_config.mixed_precision_kv = object()

    assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("is_disagg", [False, True])
def test_attention_dp_unifies_with_unsharded_heads(is_disagg):
    # Under attention DP each rank keeps every KV head, so the TP4 layouts of
    # an 8-head target and a 2-head draft are not resharded to 2 and 1.
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)
    creator = _creator(is_disagg=is_disagg, target=target, draft=draft, tp_size=4)
    creator._mapping.enable_attention_dp = True

    assert creator._dflash_kv_layout(target, torch.bfloat16)[0] == 8
    assert (
        creator._dflash_kv_layout(_model_config(kv_heads=2, head_dim=128), torch.bfloat16)[0] == 2
    )
    assert creator._should_unify_dflash_kv_cache()


def test_dflash_on_generation_worker_only_keeps_separate_cache(monkeypatch, tmp_path):
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            context_servers={},
            generation_servers={
                "speculative_config": {"decoding_type": "DFlash", "attention_backend": "TRTLLM"}
            },
        )
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)

    for _role in ("context", "generation"):
        creator = _creator(is_disagg=True, target=target, draft=draft)
        assert not creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize(
    "context_backend,generation_backend,shared",
    [
        ("TRTLLM", "TRTLLM", True),
        ("VANILLA", "TRTLLM", False),
        ("TRTLLM", "VANILLA", False),
        ("FA4", "TRTLLM", False),
        ("TRTLLM", "FA4", False),
        (None, "TRTLLM", False),
        ("TRTLLM", None, False),
    ],
)
def test_launcher_requires_trtllm_draft_attention_on_both_peers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    context_backend: str | None,
    generation_backend: str | None,
    shared: bool,
) -> None:
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    specs = []
    for backend in (context_backend, generation_backend):
        spec = {"decoding_type": "DFlash"}
        if backend is not None:
            spec["attention_backend"] = backend
        specs.append(spec)
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            context_servers={"speculative_config": specs[0]},
            generation_servers={"speculative_config": specs[1]},
        )

    assert os.environ[_SHARED_DRAFT_KV_ENV] == ("auto" if shared else "0")
    for backend in (context_backend, generation_backend):
        creator = _creator(
            is_disagg=True,
            target=_model_config(kv_heads=8, head_dim=128),
            draft=_model_config(kv_heads=8, head_dim=128),
        )
        creator._speculative_config.attention_backend = backend or "VANILLA"
        assert creator._should_unify_dflash_kv_cache() is shared


@pytest.mark.parametrize("peer_index", [0, 1], ids=["context", "generation"])
@pytest.mark.parametrize(
    "server_overrides,spec_overrides,shared",
    [
        ({"attn_backend": "VANILLA"}, {}, False),
        ({}, {"draft_len_schedule": {8: 15}}, False),
        ({}, {"max_concurrency": 8}, False),
        ({"kv_cache_config": {"tokens_per_block": 128}}, {}, False),
        ({"pipeline_parallel_size": 2}, {}, False),
        ({"context_parallel_size": 2}, {}, False),
        (
            {
                "kv_cache_compression_config": {
                    "algorithm": "quantization_for_cold_page",
                    "quant": "nvfp4",
                }
            },
            {},
            False,
        ),
        (
            {"kv_cache_config": {"dtype": "mixed_nvfp4_fp8", "mixed_precision_last_n": 64}},
            {},
            False,
        ),
        (
            {"kv_cache_config": {"dtype": "MIXED_NVFP4_BFLOAT16", "mixed_precision_last_n": 64}},
            {},
            False,
        ),
        ({"kv_cache_config": {"tokens_per_block": 16}}, {}, True),
        ({"kv_cache_config": {"tokens_per_block": 64}}, {}, True),
        ({"kv_cache_config": {"dtype": "fp8"}}, {}, True),
        ({"kv_cache_config": {"dtype": "bfloat16"}}, {}, True),
        (
            {
                "pipeline_parallel_size": 1,
                "context_parallel_size": 1,
                "kv_cache_compression_config": None,
            },
            {},
            True,
        ),
        ({}, {"draft_len_schedule": None, "max_concurrency": None}, True),
    ],
    ids=[
        "target-backend",
        "schedule",
        "concurrency",
        "page-128",
        "pipeline-parallel",
        "context-parallel",
        "compression",
        "mixed-kv",
        "mixed-kv-uppercase",
        "page-16",
        "page-64",
        "fp8-kv",
        "bf16-kv",
        "explicit-defaults",
        "nulls",
    ],
)
def test_launcher_checks_all_peer_configs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    peer_index: int,
    server_overrides: dict,
    spec_overrides: dict,
    shared: bool,
) -> None:
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    servers = [
        {
            "speculative_config": {
                "decoding_type": "DFlash",
                "attention_backend": "TRTLLM",
                "max_draft_len": 15,
            }
        }
        for _ in range(2)
    ]
    servers[peer_index].update(server_overrides)
    servers[peer_index]["speculative_config"].update(spec_overrides)
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(monkeypatch, tmp_path, servers[0], servers[1])

    assert os.environ[_SHARED_DRAFT_KV_ENV] == ("auto" if shared else "0")
    # The unchanged, locally eligible peer must follow the common decision.
    creator = _creator(
        is_disagg=True,
        target=_model_config(kv_heads=8, head_dim=128),
        draft=_model_config(kv_heads=8, head_dim=128),
    )
    assert creator._should_unify_dflash_kv_cache() is shared


@pytest.mark.parametrize(
    ("context_tokens_per_block", "generation_tokens_per_block", "shared"),
    [(128, 128, True), (64, 128, False), (16, 64, True)],
    ids=["equal-128", "mismatch-64-128", "mixed-16-64"],
)
def test_launcher_leaves_equal_page_sizes_to_the_worker_gates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    context_tokens_per_block: int,
    generation_tokens_per_block: int,
    shared: bool,
) -> None:
    """Equal pages reach both worker gates; different pages outside 16/32/64 keep separate pools.

    A manager hosting draft layers reads 128-token pages, so the launcher does not refuse them.
    """
    spec = {"decoding_type": "DSpark", "attention_backend": "TRTLLM"}
    servers = [
        {"speculative_config": spec, "kv_cache_config": {"tokens_per_block": tokens_per_block}}
        for tokens_per_block in (context_tokens_per_block, generation_tokens_per_block)
    ]
    if not shared:
        with pytest.raises(click.UsageError, match="tokens_per_block to be equal"):
            _launch_from_disagg_config(monkeypatch, tmp_path, *servers)
    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(monkeypatch, tmp_path, *servers)

    assert os.environ[_SHARED_DRAFT_KV_ENV] == ("auto" if shared else "0")
    if context_tokens_per_block == generation_tokens_per_block:
        # A plain V2 manager refuses 128-token pages on both workers alike.
        creator = _creator(
            is_disagg=True,
            target=_model_config(kv_heads=8, head_dim=128),
            draft=_model_config(kv_heads=8, head_dim=128),
        )
        creator._tokens_per_block = context_tokens_per_block
        assert "tokens_per_block=128" in creator._dflash_unify_blocker()
        assert not creator._should_unify_dflash_kv_cache()


def test_independent_workers_with_schedule_only_on_generation(monkeypatch):
    # This manager shares eligible draft layers by default even without the env setting.
    class HostingManager(KVCacheManagerV2):
        hosts_unified_draft_layers = True

    monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    target = _model_config(kv_heads=8, head_dim=128)
    draft = _model_config(kv_heads=8, head_dim=128)
    draft.pretrained_config.sliding_window = 128

    def workers():
        ctx, gen = (
            _creator(is_disagg=True, target=target, draft=draft, draft_windows=[128])
            for _ in range(2)
        )
        for worker in (ctx, gen):
            worker._kv_cache_manager_cls = HostingManager
            worker._kv_cache_config.max_attention_window = [1024]
            worker._sparse_attention_config = None
        gen._speculative_config.draft_len_schedule = {1: 7, 8: 3}
        return ctx, gen

    ctx, gen = workers()
    ctx._check_shared_draft_kv_request()
    assert ctx._should_unify_dflash_kv_cache()
    with pytest.raises(ValueError, match="draft_len_schedule.*TRTLLM_DISAGG_SHARED_DRAFT_KV=0"):
        gen._check_shared_draft_kv_request()
    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "0")
    for worker in workers():
        worker._check_shared_draft_kv_request()
        assert not worker._should_unify_dflash_kv_cache()


@pytest.mark.parametrize("request_mode", [None, "auto"], ids=["unset", "auto"])
@pytest.mark.parametrize(
    "spec",
    [
        {"decoding_type": "DSpark", "attention_backend": "TRTLLM"},
        {"decoding_type": "DFlash", "attention_backend": "TRTLLM", "draft_len_schedule": {1: 7}},
    ],
)
def test_launcher_leaves_a_one_sided_config_to_the_worker_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request_mode: str | None, spec: dict
) -> None:
    """A context-only config (a DWDP context world) cannot see how generation is launched.

    Unset, the switch stays unset so each worker decides as a separately launched generation
    worker does; "auto" still resolves to "0".
    """
    if request_mode is None:
        monkeypatch.delenv(_SHARED_DRAFT_KV_ENV, raising=False)
    else:
        monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, request_mode)
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(monkeypatch, tmp_path, {"speculative_config": spec}, None)

    assert os.environ.get(_SHARED_DRAFT_KV_ENV) == ("0" if request_mode else None)


@pytest.mark.parametrize("request_mode", [None, "auto"], ids=["unset", "auto"])
def test_launcher_leaves_tp_and_attention_dp_to_hosting_managers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request_mode: str | None
) -> None:
    """Peers differing only in TP or attention DP leave the switch unset unless it is "auto".

    Unset, a manager hosting draft layers shares on both peers (its decision compares global KV
    heads), and a plain V2 manager keeps the separate draft KV cache, as an explicit "0" would.
    """
    if request_mode is None:
        monkeypatch.delenv(_SHARED_DRAFT_KV_ENV)
    else:
        monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, request_mode)
    spec = {"decoding_type": "DSpark", "attention_backend": "TRTLLM"}
    with pytest.raises(_StopLauncher):
        _launch_from_disagg_config(
            monkeypatch,
            tmp_path,
            {"speculative_config": spec, "tensor_parallel_size": 2},
            {"speculative_config": spec, "tensor_parallel_size": 2, "enable_attention_dp": True},
        )

    assert os.environ.get(_SHARED_DRAFT_KV_ENV) == ("0" if request_mode else None)
    layout = _model_config(kv_heads=8, head_dim=128)
    for enable_attention_dp in (False, True):
        plain = _creator(is_disagg=True, target=layout, draft=layout, tp_size=2)
        plain._mapping.enable_attention_dp = enable_attention_dp
        assert not plain._should_unify_dflash_kv_cache()
        draft = _model_config(kv_heads=8, head_dim=128)
        draft.pretrained_config.sliding_window = 128
        hosting = _creator(
            is_disagg=True, target=layout, draft=draft, tp_size=2, draft_windows=[128]
        )
        hosting._mapping.enable_attention_dp = enable_attention_dp
        hosting._kv_cache_manager_cls = MiniMaxM3KVCacheManagerV2
        hosting._sparse_attention_config = SimpleNamespace(implementation="msa")
        assert hosting._should_unify_dflash_kv_cache() is (request_mode is None)


@pytest.mark.parametrize(
    "backend, tokens_per_block, reads",
    [("TRTLLM", 32, True), ("TRTLLM", 64, True), ("TRTLLM", 128, False), ("FA4", 32, False)],
)
def test_dflash_drafter_reads_managed_pages_only_at_trtllm_gen_page_sizes(
    backend: str, tokens_per_block: int, reads: bool
) -> None:
    from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM

    # GQA DSpark drafters inherit this; at 128-token pages they keep their own pool.
    drafter = SimpleNamespace(dflash_attention_backend=backend)
    assert DFlashForCausalLM.reads_managed_ctx_pages(drafter, tokens_per_block) is reads


@pytest.mark.parametrize(
    "layout",
    ["target_only", "dedicated", "shared", "shared_view", "backend_view", "registered_target"],
)
def test_draft_request_cleanup_and_forward_view(layout):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.dummy_requests import (
        DummyRequestFactory,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType as Kind
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase, draft_uses_target_offsets
    from tensorrt_llm._torch.speculative.utils import get_draft_kv_for_metadata

    target = SimpleNamespace(
        free_resources=Mock(),
        holds_draft_layers=layout in ("shared", "shared_view", "registered_target"),
    )
    private = SimpleNamespace(free_resources=Mock()) if layout == "dedicated" else None
    # A distinct forward view can delegate cleanup to the target. A second free is observable.
    view = SimpleNamespace(free_resources=target.free_resources)
    target_view = {
        "shared": target,
        "registered_target": target,
        "shared_view": view,
        "backend_view": view,
    }.get(layout)
    target.get_draft_kv_cache_view = lambda: target_view
    managers = {
        Kind.KV_CACHE_MANAGER: target,
        Kind.DRAFT_KV_CACHE_MANAGER: target if layout == "registered_target" else private,
    }
    registry = SimpleNamespace(get_resource_manager=managers.get)
    spec = SimpleNamespace(spec_dec_mode=SimpleNamespace(use_one_engine=lambda: True))
    worker = SimpleNamespace(use_separate_draft_kv_cache=True)
    forward = SpecWorkerBase.get_draft_kv_cache_manager(worker, registry)
    assert forward is (private or target_view)
    metadata = SimpleNamespace(kv_cache_manager=target, draft_kv_cache_manager=private)
    if layout == "shared_view":
        # Forward accessors may return a fresh adapter each time.
        target.get_draft_kv_cache_view = lambda: SimpleNamespace(
            free_resources=target.free_resources
        )
    assert draft_uses_target_offsets(metadata, forward) is target.holds_draft_layers
    assert get_draft_kv_for_metadata(spec, registry) is (
        view if layout == "backend_view" else private
    )

    factory = object.__new__(DummyRequestFactory)
    factory._config = SimpleNamespace(spec_config=spec)
    factory._release_request_state = None
    request = object()
    factory._free_requests([request], registry)
    target.free_resources.assert_called_once_with(request)
    if private is not None:
        private.free_resources.assert_called_once_with(request)


@pytest.mark.parametrize("shared", [False, True])
def test_dflash_sizing_and_build_use_one_ownership_decision(monkeypatch, shared):
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "1" if shared else "0")
    layout = _model_config(kv_heads=8, head_dim=128)
    layout.is_generation = True
    creator = _creator(is_disagg=True, target=layout, draft=layout)
    _configure_manager_creation(creator, monkeypatch)
    spec = creator._speculative_config
    spec.max_draft_len = 2
    spec._use_shared_kv_cache = False
    spec.spec_dec_mode.use_one_engine = lambda: True
    spec.spec_dec_mode.is_sa = lambda: False

    class RecordingManager(KVCacheManagerV2):
        get_cache_size_per_token = Mock(return_value=(1, 0))

    creator._per_manager_cache_cost(RecordingManager, layout)
    sizing = RecordingManager.get_cache_size_per_token.call_args.kwargs
    assert creator._should_create_separate_draft_kv_cache() is (not shared)
    # An already sized deployment must keep its ownership decision through construction.
    monkeypatch.setenv(_SHARED_DRAFT_KV_ENV, "0" if shared else "auto")
    create_manager = Mock(return_value=SimpleNamespace(max_seq_len=4096))
    monkeypatch.setattr(_util, "_create_kv_cache_manager", create_manager)
    creator._create_kv_cache_manager()
    allocated = create_manager.call_args.kwargs
    assert sizing.get("layer_specs") == allocated["layer_specs"]
    assert sizing.get("shared_draft_block_width") == allocated["shared_draft_block_width"]
    if shared:
        assert [s.owner.name for s in allocated["layer_specs"]] == [
            "TARGET",
            "TARGET",
            "DRAFT",
            "DRAFT",
        ]
        assert allocated["layer_mask"] is None
    else:
        assert allocated["layer_specs"] is None
        assert allocated["layer_mask"] == [True, True]
