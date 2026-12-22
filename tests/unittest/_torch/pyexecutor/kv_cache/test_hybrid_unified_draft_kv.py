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
"""A standalone drafter's KV layers in a hybrid (recurrent + MLA) target manager.

Kimi K3's manager is the hybrid manager that appends a drafter's layers; the
shared hybrid base describes only the model's own.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fp4_mla.cache_layout import Fp4MlaCacheLayout
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KimiK3HybridCacheManager,
    _insert_draft_pool_ratio,
)
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import common as mamba_common
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import mamba_cache_manager_v2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo
from tensorrt_llm.quantization.mode import QuantMode
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    GpuCacheTierConfig,
    KVCacheManagerConfig,
    LayerId,
    RegionAllocationUnit,
    RegionBuffer,
    RegionConfig,
    RemoteCacheTierConfig,
    ReusePolicy,
    SsmLayerConfig,
)

pytestmark = pytest.mark.cpu_only

_NUM_TARGET_LAYERS = 6
_NUM_DRAFT_LAYERS = 2


def _mla_config(*, num_layers, kv_quant_algo=None):
    pretrained = SimpleNamespace(
        num_hidden_layers=num_layers,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hidden_size=7168,
        torch_dtype=torch.bfloat16,
    )
    return SimpleNamespace(
        pretrained_config=pretrained,
        quant_config=SimpleNamespace(
            quant_mode=QuantMode.from_quant_algo(kv_cache_quant_algo=kv_quant_algo)
        ),
    )


def _creator(
    *, manager_cls=KimiK3HybridCacheManager, reads_pages=True, tp_size=16, is_disagg=False
):
    """A Kimi K3-like creator: NVFP4 MLA target, FP8 MLA drafter."""
    target = _mla_config(num_layers=_NUM_TARGET_LAYERS, kv_quant_algo=QuantAlgo.NVFP4)
    draft = _mla_config(num_layers=_NUM_DRAFT_LAYERS, kv_quant_algo=QuantAlgo.FP8)
    creator = object.__new__(KvCacheCreator)
    creator._speculative_config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(
            is_dflash=lambda: False, is_dspark=lambda: True, is_external_drafter=lambda: True
        ),
        attention_backend="CUTEDSL",
        draft_is_embedded_in_target=False,
        _allow_separate_draft_kv_cache=True,
        draft_len_schedule=None,
    )
    creator._draft_config = draft
    creator._mapping = Mapping(world_size=tp_size, tp_size=tp_size, enable_attention_dp=True)
    creator._tokens_per_block = 128
    creator._max_seq_len = 4096
    creator._unification_max_seq_len = 4096
    creator._kv_cache_config = SimpleNamespace(max_attention_window=None)
    creator._get_draft_max_attention_window = lambda max_seq_len, kv_cache_config: None
    creator._llm_args = SimpleNamespace(attn_backend="TRTLLM", kv_cache_compression_config=None)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(
            model_config=target,
            config=SimpleNamespace(torch_dtype=torch.bfloat16),
            draft_model=SimpleNamespace(
                reads_managed_ctx_pages=lambda tokens_per_block: reads_pages
            ),
        )
    )
    creator._kv_cache_manager_cls = manager_cls
    creator._is_disagg = is_disagg
    creator._get_draft_kv_model_config = lambda: draft
    return creator


@pytest.fixture(autouse=True)
def _shared_draft_kv_auto(monkeypatch):
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "auto")


def test_k3_like_drafter_shares_the_hybrid_manager():
    creator = _creator()

    assert creator._dflash_unify_blocker() is None
    assert creator._should_unify_dflash_kv_cache()
    assert not creator._should_create_separate_draft_kv_cache()


def test_hybrid_manager_without_opt_in_keeps_separate_cache():
    creator = _creator(manager_cls=MambaHybridCacheManagerV2)

    assert "cannot hold draft layers" in creator._dflash_unify_blocker()


def test_drafter_not_reading_manager_pages_keeps_separate_cache():
    creator = _creator(reads_pages=False)

    assert "does not read paged draft KV" in creator._dflash_unify_blocker()


def test_hybrid_target_gets_only_the_draft_layer_specs():
    specs = _creator()._build_unified_dflash_layer_specs(SimpleNamespace(max_attention_window=None))

    assert [spec.global_layer_id for spec in specs] == [
        _NUM_TARGET_LAYERS + i for i in range(_NUM_DRAFT_LAYERS)
    ]
    for spec in specs:
        assert spec.owner is KVCacheLayerOwner.DRAFT
        assert (spec.dtype, spec.num_kv_heads, spec.head_dim) == (DataType.FP8, 1, 576)
        assert spec.buffer_roles == (Role.KEY,)


def test_hybrid_cache_size_per_token_adds_the_draft_layer_bytes(monkeypatch):
    estimate_kwargs = []

    def fake_estimate(*args, **kwargs):
        estimate_kwargs.append(kwargs)
        return 100, 7

    monkeypatch.setattr(mamba_cache_manager_v2, "_estimate_mamba_hybrid_cache_cost", fake_estimate)
    specs = (_draft_spec(_NUM_TARGET_LAYERS), _draft_spec(_NUM_TARGET_LAYERS + 1))
    common = dict(max_batch_size=4, kv_cache_config=KvCacheConfig(), tokens_per_block=32)

    without_draft = KimiK3HybridCacheManager.get_cache_size_per_token(
        SimpleNamespace(), Mapping(), **common
    )
    with_draft = KimiK3HybridCacheManager.get_cache_size_per_token(
        SimpleNamespace(), Mapping(), layer_specs=specs, shared_draft_block_width=16, **common
    )

    draft_bytes = sum(spec.bytes_per_token() for spec in specs)
    assert draft_bytes > 0
    assert with_draft == (without_draft[0] + draft_bytes, without_draft[1])
    for kwargs in estimate_kwargs:
        assert "layer_specs" not in kwargs
        assert "shared_draft_block_width" not in kwargs


@pytest.mark.parametrize(
    ("target_attention_bytes", "expected_scratch_bytes"),
    # Kimi K3 c383: context server 9072 + 2880 = 11952 B per token, generation
    # server 15408 + 2880 = 18288 B per token.
    [(9072, 1147392), (15408, 1755648)],
    ids=["c383_ctx", "c383_gen"],
)
def test_hybrid_cache_size_reserves_the_draft_scratch_of_every_request(
    monkeypatch, target_attention_bytes, expected_scratch_bytes
):
    """Each of max_batch_size requests holds max_draft_len + 1 tokens beyond
    its history in the target's attention layers and the draft layers."""
    monkeypatch.setattr(
        mamba_common.KVCacheManager,
        "get_cache_size_per_token",
        lambda *args, **kwargs: target_attention_bytes,
    )
    monkeypatch.setattr(
        mamba_common,
        "_local_state_layers",
        lambda *args, **kwargs: (
            SimpleNamespace(
                dtype=torch.bfloat16,
                mamba_ssm_cache_dtype=torch.float32,
                num_heads=4,
                head_dim=8,
                state_size=8,
                n_groups=4,
                conv_kernel=4,
            ),
            {0: 0, 1: 1, 2: 2},
            1,
        ),
    )
    # Kimi K3's KDA seed and replay estimates read the model config and do not depend on the drafter.
    for hook in ("_extra_state_bytes_per_rank", "_estimate_fixed_region_bytes"):
        monkeypatch.setattr(
            KimiK3HybridCacheManager, hook, getattr(MambaHybridCacheManagerV2, hook)
        )
    max_batch_size, max_draft_len = 16, 5
    specs = tuple(_draft_spec(_NUM_TARGET_LAYERS + i) for i in range(5))
    common = dict(
        max_batch_size=max_batch_size,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
        tokens_per_block=128,
        spec_config=MTPDecodingConfig(max_draft_len=max_draft_len),
    )

    without_draft = KimiK3HybridCacheManager.get_cache_size_per_token(object(), Mapping(), **common)
    with_draft = KimiK3HybridCacheManager.get_cache_size_per_token(
        object(), Mapping(), layer_specs=specs, shared_draft_block_width=5, **common
    )

    bytes_per_token = with_draft[0]
    assert bytes_per_token == target_attention_bytes + 5 * 576
    assert expected_scratch_bytes == max_batch_size * (max_draft_len + 1) * bytes_per_token
    assert with_draft[1] - without_draft[1] == expected_scratch_bytes


def test_plain_target_still_gets_target_and_draft_specs():
    creator = _creator(manager_cls=KVCacheManagerV2)
    specs = creator._build_unified_dflash_layer_specs(SimpleNamespace(max_attention_window=[4096]))

    owners = [spec.owner for spec in specs]
    assert (
        owners
        == [KVCacheLayerOwner.TARGET] * _NUM_TARGET_LAYERS
        + [KVCacheLayerOwner.DRAFT] * _NUM_DRAFT_LAYERS
    )


def test_layer_spec_split_follows_the_manager_declaration() -> None:
    """A manager that lays out its own target layers gets only the drafter's, hybrid or not."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager

    class SelfDescribingManager(KVCacheManagerV2):
        describes_own_target_layers = True

        @classmethod
        def accepts_appended_draft_layers(cls) -> bool:
            return True

    assert CSA2CacheManager.describes_own_target_layers is True
    for manager_cls in (SelfDescribingManager, CSA2CacheManager):
        creator = _creator(manager_cls=manager_cls)
        specs = creator._build_unified_dflash_layer_specs(
            SimpleNamespace(max_attention_window=None)
        )

        assert [spec.owner for spec in specs] == [KVCacheLayerOwner.DRAFT] * _NUM_DRAFT_LAYERS


def _declaring_creator(draft_kv_dtype):
    """A creator whose drafter config inherits the target's NVFP4 KV algo."""
    creator = _creator()
    del creator._get_draft_kv_model_config  # the real resolution
    creator._draft_config = SimpleNamespace(
        pretrained_config=creator._draft_config.pretrained_config,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4),
    )
    if draft_kv_dtype is not None:
        creator._model_engine.model.draft_model.draft_kv_dtype = draft_kv_dtype
    return creator


@pytest.mark.parametrize(
    ("draft_kv_dtype", "expected"),
    [(torch.float8_e4m3fn, DataType.FP8), (None, DataType.BF16), (torch.bfloat16, DataType.BF16)],
)
def test_drafter_declared_kv_dtype_sets_the_draft_pool_dtype(draft_kv_dtype, expected):
    """The drafter's draft_kv_dtype wins over the KV algo the target stamps on
    its config; without a declaration the pool keeps the drafter's weights dtype."""
    creator = _declaring_creator(draft_kv_dtype)

    config = creator._get_draft_kv_model_config()

    assert creator._layer_spec_dtype(config, torch.bfloat16) == expected
    # The loaded drafter's own config is not modified.
    assert creator._draft_config.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
    specs = creator._build_unified_dflash_layer_specs(SimpleNamespace(max_attention_window=None))
    assert {spec.dtype for spec in specs} == {expected}
    # One MLA latent row per token and layer: 576 bytes in FP8.
    assert {(spec.num_kv_heads, spec.head_dim, tuple(spec.buffer_roles)) for spec in specs} == {
        (1, 576, (Role.KEY,))
    }


def test_unsupported_declared_draft_kv_dtype_is_rejected():
    creator = _declaring_creator(torch.float32)

    with pytest.raises(ValueError, match="Unsupported draft_kv_dtype"):
        creator._get_draft_kv_model_config()


def test_declared_draft_kv_dtype_other_than_the_weights_dtype_is_rejected():
    """An unquantized draft pool is stored in the drafter's weights dtype (bf16 here)."""
    creator = _declaring_creator(torch.float16)

    with pytest.raises(ValueError, match="weights dtype"):
        creator._get_draft_kv_model_config()


def test_declared_draft_kv_dtype_must_be_a_torch_dtype():
    creator = _declaring_creator("fp8")

    with pytest.raises(ValueError, match="must be a torch.dtype"):
        creator._get_draft_kv_model_config()


def test_k3_like_drafter_shares_the_hybrid_manager_in_disagg():
    # NVFP4 target pages and FP8 draft pages: both K-only, so both transfer.
    creator = _creator(is_disagg=True)

    assert creator._dflash_unify_blocker() is None
    assert creator._should_unify_dflash_kv_cache()


@pytest.mark.parametrize(
    ("target", "draft", "compatible"),
    [
        # K-only latents move whole on every rank, whatever each side's dtype.
        ((1, 576, DataType.NVFP4, True), (1, 576, DataType.FP8, True), True),
        ((1, 576, DataType.NVFP4, True), (1, 576, DataType.BF16, True), True),
        # Head-sliced NVFP4 views need an identical layout.
        ((8, 128, DataType.NVFP4, False), (8, 128, DataType.BF16, False), False),
        ((8, 128, DataType.FP8, False), (8, 128, DataType.BF16, False), True),
    ],
)
def test_disagg_layout_compatibility(target, draft, compatible):
    assert KvCacheCreator._dflash_disagg_layouts_compatible(target, draft) is compatible


def _draft_spec(layer_id, dtype=DataType.FP8):
    return KVCacheLayerSpec(
        global_layer_id=layer_id,
        owner=KVCacheLayerOwner.DRAFT,
        dtype=dtype,
        num_kv_heads=1,
        head_dim=576,
        buffer_roles=(Role.KEY,),
    )


def test_append_draft_layers_follows_the_target_layers():
    specs = (_draft_spec(4), _draft_spec(5))

    mamba_mask, attention_mask, heads = KimiK3HybridCacheManager._append_draft_layers(
        specs, [True, False, True, False], [False, True, False, True], 1, k_only=True
    )

    assert mamba_mask == [True, False, True, False, False, False]
    assert attention_mask == [False, True, False, True, True, True]
    assert heads == [1, 1, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "specs, match",
    [
        ((_draft_spec(5),), "after the target layers"),
        (
            (
                KVCacheLayerSpec(
                    global_layer_id=4,
                    owner=KVCacheLayerOwner.TARGET,
                    dtype=DataType.FP8,
                    num_kv_heads=1,
                    head_dim=576,
                    buffer_roles=(Role.KEY,),
                ),
            ),
            "only draft-owned layers",
        ),
    ],
)
def test_append_draft_layers_rejects_other_layouts(specs, match):
    with pytest.raises(ValueError, match=match):
        KimiK3HybridCacheManager._append_draft_layers(
            specs, [True, False, True, False], [False, True, False, True], 1, k_only=True
        )


def test_shared_hybrid_manager_appends_no_layers():
    manager = object.__new__(MambaHybridCacheManagerV2)

    masks = manager._append_layers([True, False], [False, True], 1, k_only=True)

    assert masks == ([True, False], [False, True], 1)
    manager._bind_appended_layers()
    assert manager._appended_draft_layer_specs == {}


def test_shared_hybrid_manager_rejects_layer_specs():
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    with pytest.raises(ValueError, match="describes its layers itself"):
        MambaHybridCacheManagerV2(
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
            kv_cache_config=KvCacheConfig(),
            kv_cache_type=CacheTypeCpp.SELFKONLY,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=128,
            max_batch_size=1,
            mapping=Mapping(),
            layer_mask=[False, True],
            layer_specs=(_draft_spec(2),),
        )


def test_k3_manager_binds_its_draft_layers_to_local_layer_ids():
    manager = object.__new__(KimiK3HybridCacheManager)
    manager._draft_layer_specs = (_draft_spec(4), _draft_spec(5))

    mamba_mask, attention_mask, heads = manager._append_layers(
        [True, False, True, False], [False, True, False, True], 1, k_only=True
    )
    assert mamba_mask == [True, False, True, False, False, False]
    assert attention_mask == [False, True, False, True, True, True]
    assert heads == [1] * 6

    # This rank keeps target layers 1 and 3 and draft layer 5.
    manager.pp_layers = [1, 3, 5]
    manager._bind_appended_layers()
    assert manager._appended_draft_layer_specs == {2: _draft_spec(5)}


def test_draft_pool_ratio_holds_the_scarcest_target_token_capacity():
    # Lifecycles in registration order: recurrent state, FP4 MLA, FP8 MLA,
    # draft, HP ring.
    block_bytes = [1000, 400, 50, 300, 50]
    full_history = [False, True, True, True, False]
    target_ratio = [0.45, 0.4, 0.1, 0.05]

    ratio = _insert_draft_pool_ratio(target_ratio, block_bytes, full_history, 3)

    assert sum(ratio) == pytest.approx(1.0)
    # Blocks per lifecycle are proportional to share / block bytes; the FP4
    # lifecycle is the scarcer full-history one (0.4/400 < 0.1/50).
    assert ratio[3] / block_bytes[3] == pytest.approx(ratio[1] / block_bytes[1])
    assert [ratio[i] for i in (0, 1, 2, 4)] == pytest.approx(
        [share * (1 - ratio[3]) for share in target_ratio]
    )


def test_draft_pool_ratio_needs_one_share_per_target_lifecycle():
    with pytest.raises(ValueError, match="2 entries for 3 target layer groups"):
        _insert_draft_pool_ratio([0.5, 0.5], [1, 1, 1, 1], [True] * 4, 1)


# Kimi K3 with a DSpark drafter, one representative layer per layer group in
# registration order: recurrent state, FP4 MLA, FP8 MLA, draft, HP ring. The
# FP8 MLA and draft layers are windowed just past max_seq_len, so each is a
# full-history layer group of its own.
_K3_MAX_SEQ_LEN = 996672
_K3_FP4_BLOCK_BYTES = 22 * 128 * 360
_K3_FP8_BLOCK_BYTES = 2 * 128 * 576
_K3_DRAFT_BLOCK_BYTES = 128 * 576
_K3_TARGET_POOL_RATIO = [0.14, 0.635, 0.205, 0.02]


def _k3_draft_pool_ratio_config(pool_ratio):
    manager = object.__new__(KimiK3HybridCacheManager)
    manager._draft_layer_specs = (_draft_spec(7),)
    manager.layer_offsets = {7: 3}
    manager.max_seq_len = _K3_MAX_SEQ_LEN
    config = KVCacheManagerConfig(
        tokens_per_block=128,
        cache_tiers=[GpuCacheTierConfig(quota=96 << 30)],
        layers=[
            SsmLayerConfig(layer_id=LayerId(0), buffers=[BufferConfig(role="ssm", size=64 << 20)]),
            AttentionLayerConfig(
                layer_id=LayerId(1), buffers=[BufferConfig(role="key", size=_K3_FP4_BLOCK_BYTES)]
            ),
            AttentionLayerConfig(
                layer_id=LayerId(2),
                buffers=[BufferConfig(role="key", size=_K3_FP8_BLOCK_BYTES)],
                sliding_window_size=_K3_MAX_SEQ_LEN + 2,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(3),
                buffers=[BufferConfig(role="key", size=_K3_DRAFT_BLOCK_BYTES)],
                sliding_window_size=_K3_MAX_SEQ_LEN + 4,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(4),
                buffers=[BufferConfig(role=Role.MLA_HP_TAIL, size=22 * 19 * 576 * 2)],
                sliding_window_size=19,
            ),
        ],
        initial_pool_ratio=pool_ratio,
        # SSM layers require it; MambaHybridCacheManagerV2._build_cache_config sets it.
        commit_min_snapshot=True,
    )
    return manager, config


def test_k3_target_pool_ratio_gets_the_draft_share_inserted():
    manager, config = _k3_draft_pool_ratio_config(_K3_TARGET_POOL_RATIO)

    resolved = manager._with_draft_pool_ratio(config).initial_pool_ratio

    assert len(resolved) == 5 and sum(resolved) == pytest.approx(1.0)
    draft = resolved[3]
    assert 0 < draft < 1
    assert [resolved[i] for i in (0, 1, 2, 4)] == pytest.approx(
        [share * (1 - draft) for share in _K3_TARGET_POOL_RATIO]
    )
    # Token parity with the scarcer full-history target group (FP4 MLA here).
    assert draft / _K3_DRAFT_BLOCK_BYTES == pytest.approx(
        min(resolved[1] / _K3_FP4_BLOCK_BYTES, resolved[2] / _K3_FP8_BLOCK_BYTES)
    )


def test_k3_pool_ratio_with_one_share_per_layer_group_is_used_as_given():
    manager, config = _k3_draft_pool_ratio_config([0.1, 0.5, 0.2, 0.18, 0.02])
    assert manager._with_draft_pool_ratio(config) is config


@pytest.mark.parametrize(
    "configured",
    [
        pytest.param(_K3_TARGET_POOL_RATIO, id="fp4-limits-draft"),
        pytest.param([0.14, 0.80, 0.04, 0.02], id="fp8-limits-draft"),
        pytest.param([0.1, 0.5, 0.2, 0.18, 0.02], id="explicit-draft"),
    ],
)
def test_k3_mla_regions_preserve_each_configured_pool_weight(configured):
    manager, config = _k3_draft_pool_ratio_config(configured)
    legacy = manager._with_draft_pool_ratio(config).initial_pool_ratio
    ssm, fp4, fp8, draft, hp = config.layers

    def region(name, layer_id, buffer, window=None):
        return RegionConfig(
            name=name,
            allocation_unit=RegionAllocationUnit.TOKEN_BLOCK,
            reuse_policy=ReusePolicy.REQUIRED,
            buffers=[RegionBuffer(layer_id, buffer)],
            window_size=window,
        )

    config = replace(
        config,
        layers=[
            ssm,
            AttentionLayerConfig(layer_id=fp4.layer_id, buffers=[]),
            AttentionLayerConfig(layer_id=fp8.layer_id, buffers=[]),
            draft,
        ],
        regions=[
            region("fp4_mla_latent", fp4.layer_id, fp4.buffers[0]),
            region("fp8_mla_latent", fp8.layer_id, fp8.buffers[0]),
            region("mla_hp_ring", fp4.layer_id, hp.buffers[0], hp.sliding_window_size),
        ],
    )
    # Native id order puts the layer-backed drafter before the three regions.
    assert manager._with_draft_pool_ratio(config).initial_pool_ratio == pytest.approx(
        [legacy[0], legacy[3], legacy[1], legacy[2], legacy[4]]
    )


@pytest.mark.parametrize("count", [2, 4, 5, 6, 7])
def test_k3_pool_ratio_with_draft_records(count, tmp_path):
    manager, config = _k3_draft_pool_ratio_config(None)
    manager._kda_replay = SimpleNamespace(draft_records=True)
    ssm, fp4, fp8, draft, hp = config.layers
    recurrent = RegionConfig(
        name="recurrent_state",
        reuse_policy=ReusePolicy.REQUIRED,
        buffers=[RegionBuffer(ssm.layer_id, BufferConfig(role="ssm_state", size=64 << 20))],
    )
    replay = RegionConfig(
        name="replay_state",
        fixed_slot_count=4,
        buffers=[RegionBuffer(ssm.layer_id, BufferConfig(role="kda_state_tok", size=1 << 20))],
    )
    regions = [recurrent]
    for name, layer, plane, window in [
        ("fp4_mla_latent", fp4, fp4.buffers[0], None),
        ("fp8_mla_latent", fp8, fp8.buffers[0], None),
        ("mla_hp_ring", fp4, hp.buffers[0], 19),
    ]:
        regions.append(
            RegionConfig(
                name=name,
                allocation_unit=RegionAllocationUnit.TOKEN_BLOCK,
                reuse_policy=ReusePolicy.REQUIRED,
                window_size=window,
                buffers=[RegionBuffer(layer.layer_id, plane)],
            )
        )
    regions.append(replay)
    weights = list(range(1, count + 1))
    ratio = [weight / sum(weights) for weight in weights]
    config = replace(
        config,
        layers=[
            SsmLayerConfig(layer_id=ssm.layer_id, buffers=[]),
            AttentionLayerConfig(layer_id=fp4.layer_id, buffers=[]),
            AttentionLayerConfig(layer_id=fp8.layer_id, buffers=[]),
            draft,
        ],
        regions=regions,
        initial_pool_ratio=ratio,
    )
    if count not in (4, 5, 6):
        with pytest.raises(
            ValueError, match="Accepted lengths: 4, 5, 6.*recurrent_state.*mla_hp_ring"
        ):
            manager._with_draft_pool_ratio(config)
        return
    drafter, recurrent, fp4, fp8, hp, replay = manager._with_draft_pool_ratio(
        config
    ).initial_pool_ratio
    if count == 6:
        assert [recurrent, fp4, fp8, drafter, hp, replay] == pytest.approx(ratio)
    elif count == 5:
        assert [recurrent + replay, fp4, fp8, drafter, hp] == pytest.approx(ratio)
        remote = RemoteCacheTierConfig(
            quota=2 << 30, path=str(tmp_path), pool_ratio=[12, 4, 3, 2, 1]
        )
        resolved = manager._with_draft_pool_ratio(
            replace(config, cache_tiers=[config.cache_tiers[0], remote])
        )
        assert resolved.cache_tiers[1].pool_ratio == pytest.approx(
            [2, 12 * 64 / 65, 4, 3, 1, 12 / 65]
        )
    else:
        assert drafter / _K3_DRAFT_BLOCK_BYTES == pytest.approx(
            min(fp4 / _K3_FP4_BLOCK_BYTES, fp8 / _K3_FP8_BLOCK_BYTES)
        )
        assert [recurrent + replay, fp4, fp8, hp] == pytest.approx(
            [weight * (1 - drafter) for weight in ratio]
        )


@pytest.mark.parametrize("hot", [None, [0.8, 0.2]])
def test_k3_remote_pool_ratio_keeps_recurrent_weight(hot, tmp_path):
    manager, config = _k3_draft_pool_ratio_config(hot)
    ssm, mla = config.layers[:2]
    manager._draft_layer_specs = ()
    remote = RemoteCacheTierConfig(quota=2 << 30, path=str(tmp_path), pool_ratio=[8, 2])
    recurrent = RegionConfig(
        name="recurrent_state",
        reuse_policy=ReusePolicy.REQUIRED,
        buffers=[RegionBuffer(ssm.layer_id, BufferConfig(role="ssm_state", size=64 << 20))],
    )
    config = replace(
        config,
        layers=[SsmLayerConfig(layer_id=ssm.layer_id, buffers=[]), mla],
        regions=[recurrent],
        cache_tiers=[config.cache_tiers[0], remote],
    )
    resolved = manager._with_draft_pool_ratio(config)
    if hot is None:
        assert resolved.initial_pool_ratio is None
    else:
        assert resolved.initial_pool_ratio == pytest.approx([0.2, 0.8])
    assert resolved.cache_tiers[1].pool_ratio == [2, 8]
    assert config.cache_tiers[1].pool_ratio == [8, 2]


def test_k3_pool_ratio_of_another_length_is_rejected():
    manager, config = _k3_draft_pool_ratio_config([0.5, 0.5])
    with pytest.raises(ValueError, match="Accepted lengths: 4, 5"):
        manager._with_draft_pool_ratio(config)


def test_base_manager_hooks_read_appended_draft_specs():
    manager = object.__new__(KVCacheManagerV2)
    manager.layer_specs = None
    manager.dtype = DataType.NVFP4
    manager.kv_factor = 1
    manager.pp_layers = [0, 1, 6]
    manager.layer_offsets = {0: 0, 1: 1, 6: 2}
    manager._legacy_draft_layer_ids = set()
    manager._appended_draft_layer_specs = {2: _draft_spec(6)}

    assert manager.get_layer_owner(6) is KVCacheLayerOwner.DRAFT
    assert manager.get_layer_owner(1) is KVCacheLayerOwner.TARGET
    assert manager.draft_layer_ids == (6,)
    assert manager.get_draft_kv_cache_view() is manager
    assert manager._get_layer_dtype_by_local_id(2) == DataType.FP8
    assert manager._get_layer_dtype_by_local_id(1) == DataType.NVFP4
    assert manager._get_buffer_roles_for_layer(2) == [Role.KEY]
    assert manager.get_layer_bytes_per_token(2, Role.ALL) == 576
    assert manager.get_layer_cache_spec(6) == _draft_spec(6)


def test_fp4_mla_transfer_ids_of_appended_draft_layers():
    # Target layer 0 is recurrent, 1 is FP4 MLA (HP ring at virtual layer 4),
    # 2 is an FP8 fallback layer, local 3 is draft layer 6.
    layout = SimpleNamespace(
        _manager=SimpleNamespace(
            pp_layers=[0, 1, 2, 6],
            _appended_draft_layer_specs={3: _draft_spec(6)},
        ),
        _cache_manager_layer_ids=[1],
        _fp4_mla_compact_to_local=[1],
        _fp8_mla_manager_layer_ids=[2],
        _hp_manager_layer_ids=[4],
    )
    ids = [Fp4MlaCacheLayout._fp4_mla_disagg_global_layer_id(layout, layer) for layer in range(5)]

    assert ids == [None, 2, 4, 12, 3]


@pytest.mark.parametrize("reads_helix_pages", [True, False])
def test_helix_target_shares_only_with_a_helix_sharding_drafter(reads_helix_pages):
    # Kimi K3 helix8 generation: TP1 x CP8, no attention DP.
    creator = _creator(tp_size=1, is_disagg=True)
    creator._mapping = Mapping(world_size=8, cp_size=8, cp_config={"cp_type": "HELIX"})
    creator._model_engine.model.draft_model.reads_helix_sharded_ctx_pages = reads_helix_pages

    blocker = creator._dflash_unify_blocker()

    if reads_helix_pages:
        assert blocker is None
    else:
        assert "does not read a helix-sharded context" in blocker
