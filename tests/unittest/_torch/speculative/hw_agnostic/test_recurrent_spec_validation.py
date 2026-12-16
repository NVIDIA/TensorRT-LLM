# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import transformers
from torch import nn

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm._torch.configs import NemotronHConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_speculative
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy import (
    CppMambaHybridCacheManager,
    MixedMambaHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.draft_target import DraftTargetOneModelWorker
from tensorrt_llm._torch.speculative.dspark import DSparkWorker, DSv4DSparkWorker
from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker, MTPEagleWorker
from tensorrt_llm._torch.speculative.eagle3_dynamic_tree import Eagle3OneModelDynamicTreeWorker
from tensorrt_llm._torch.speculative.mtp import MTPWorker
from tensorrt_llm._torch.speculative.mtp_dynamic_tree import MTPEagleDynamicTreeWorker
from tensorrt_llm._torch.speculative.pard import PARDWorker
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    DraftTargetDecodingConfig,
    DSparkDecodingConfig,
    Eagle3DecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    PARDDecodingConfig,
    SADecodingConfig,
    SaveHiddenStatesDecodingConfig,
    TorchLlmArgs,
    UserProvidedDecodingConfig,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _qwen3_next_config(layer_types: list[str] | None = None) -> transformers.Qwen3NextConfig:
    resolved_types = layer_types or ["linear_attention", "full_attention"]
    return transformers.Qwen3NextConfig(
        architectures=["Qwen3NextForCausalLM"],
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=len(resolved_types),
        layer_types=resolved_types,
        full_attention_interval=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=256,
        partial_rotary_factor=0.25,
        torch_dtype="bfloat16",
    )


def _nemotron_h_config(pattern: str = "M*") -> NemotronHConfig:
    return NemotronHConfig.from_dict(
        {
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "hybrid_override_pattern": pattern,
            "num_hidden_layers": len(pattern),
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 256,
            "vocab_size": 256,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "chunk_size": 128,
            "n_groups": 2,
            "mamba_num_heads": 4,
            "mamba_head_dim": 64,
            "rms_norm_eps": 1e-5,
        }
    )


def _llama_config() -> transformers.LlamaConfig:
    return transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=256,
        torch_dtype="bfloat16",
    )


def _dummy_drafter() -> object:
    return SimpleNamespace(prepare_draft_tokens=lambda *args, **kwargs: None)


def _embedded_dspark_config(max_draft_len: int = 4) -> DSparkDecodingConfig:
    cfg = DSparkDecodingConfig(max_draft_len=max_draft_len, speculative_model=None)
    cfg.__dict__["draft_is_embedded_in_target"] = True
    return cfg


def _eagle3_dynamic_tree_config() -> Eagle3DecodingConfig:
    return Eagle3DecodingConfig(
        max_draft_len=2,
        speculative_model="draft",
        use_dynamic_tree=True,
        dynamic_tree_max_topK=2,
    )


def _eagle3_mismatched_linear_width_config() -> Eagle3DecodingConfig:
    return Eagle3DecodingConfig(
        max_draft_len=2,
        max_total_draft_tokens=4,
        speculative_model="draft",
    )


def _mtp_dynamic_tree_config() -> MTPDecodingConfig:
    return MTPDecodingConfig(
        max_draft_len=2,
        use_dynamic_tree=True,
        dynamic_tree_max_topK=2,
    )


def _mtp_dynamic_tree_chain_config() -> MTPDecodingConfig:
    return MTPDecodingConfig(
        max_draft_len=2,
        use_dynamic_tree=True,
        dynamic_tree_max_topK=1,
    )


def _run_model_loader_validation(
    monkeypatch: pytest.MonkeyPatch,
    pretrained_cfg,
    spec_config,
    *,
    use_v2: bool = True,
    enable_block_reuse: bool = False,
) -> ModelConfig:
    llm_args = TorchLlmArgs(
        model="dummy",
        speculative_config=spec_config,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=use_v2,
            enable_block_reuse=enable_block_reuse,
        ),
    )
    loader = ModelLoader(
        llm_args=llm_args,
        mapping=Mapping(),
        spec_config=spec_config,
        sparse_attention_config=None,
        max_num_tokens=128,
        max_seq_len=128,
    )
    model_cfg = ModelConfig(pretrained_config=pretrained_cfg, spec_config=spec_config)
    checkpoint_loader = MagicMock()
    checkpoint_loader.load_config.return_value = model_cfg
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.model_loader.modeling_v2_resolve_on_all_ranks",
        lambda cfg, args: None,
    )
    return loader._load_and_validate_config("dummy", checkpoint_loader)


@pytest.mark.parametrize(
    "spec_config,model_config,expected_cls",
    [
        (MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True), None, MTPWorker),
        (MTPDecodingConfig(max_draft_len=2), None, MTPEagleWorker),
        (
            MTPDecodingConfig(max_draft_len=2, use_dynamic_tree=True, dynamic_tree_max_topK=2),
            None,
            MTPEagleDynamicTreeWorker,
        ),
        (
            Eagle3DecodingConfig(max_draft_len=2, speculative_model="draft"),
            None,
            Eagle3OneModelWorker,
        ),
        (_eagle3_dynamic_tree_config(), None, Eagle3OneModelDynamicTreeWorker),
        (PARDDecodingConfig(max_draft_len=4, speculative_model="draft"), None, PARDWorker),
        (DFlashDecodingConfig(max_draft_len=4, speculative_model="draft"), None, DFlashWorker),
        (DSparkDecodingConfig(max_draft_len=4, speculative_model="draft"), None, DSparkWorker),
        (
            _embedded_dspark_config(max_draft_len=4),
            SimpleNamespace(sparse_attention_config=None),
            DSv4DSparkWorker,
        ),
        (
            _embedded_dspark_config(max_draft_len=4),
            SimpleNamespace(sparse_attention_config=SimpleNamespace(algorithm="csa2")),
            DSv41DSparkWorker,
        ),
        (
            DraftTargetDecodingConfig(max_draft_len=4, speculative_model="draft"),
            None,
            DraftTargetOneModelWorker,
        ),
        (NGramDecodingConfig(max_draft_len=4), None, None),
    ],
)
def test_resolve_spec_worker_cls(spec_config, model_config, expected_cls) -> None:
    from tensorrt_llm._torch.speculative.utils import resolve_spec_worker_cls

    assert resolve_spec_worker_cls(spec_config, model_config) is expected_cls


@pytest.mark.parametrize(
    "spec_config",
    [
        pytest.param(PARDDecodingConfig(max_draft_len=4, speculative_model="draft"), id="pard-k4"),
        pytest.param(PARDDecodingConfig(max_draft_len=2, speculative_model="draft"), id="pard-k2"),
        pytest.param(PARDDecodingConfig(max_draft_len=1, speculative_model="draft"), id="pard-k1"),
        pytest.param(
            DraftTargetDecodingConfig(max_draft_len=4, speculative_model="draft"),
            id="draft-target",
        ),
        pytest.param(_embedded_dspark_config(max_draft_len=4), id="dspark-embedded"),
        pytest.param(_eagle3_dynamic_tree_config(), id="eagle3-dynamic-tree"),
        pytest.param(_eagle3_mismatched_linear_width_config(), id="eagle3-linear-width-mismatch"),
        pytest.param(NGramDecodingConfig(max_draft_len=4), id="ngram-default"),
        pytest.param(
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            id="user-provided",
        ),
    ],
)
def test_validate_recurrent_spec_config_rejects_unsupported(spec_config) -> None:
    from tensorrt_llm._torch.speculative.utils import validate_recurrent_spec_config

    with pytest.raises(UnsupportedError):
        validate_recurrent_spec_config(spec_config)


@pytest.mark.parametrize(
    "spec_config",
    [
        pytest.param(None, id="none"),
        pytest.param(SaveHiddenStatesDecodingConfig(output_directory="/tmp/hs"), id="save-state"),
        pytest.param(MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True), id="mtp-vanilla"),
        pytest.param(MTPDecodingConfig(max_draft_len=3), id="mtp-eagle"),
        pytest.param(Eagle3DecodingConfig(max_draft_len=3, speculative_model="draft"), id="eagle3"),
        pytest.param(SADecodingConfig(max_draft_len=4), id="sa"),
        pytest.param(DFlashDecodingConfig(max_draft_len=4, speculative_model="draft"), id="dflash"),
        pytest.param(
            DSparkDecodingConfig(max_draft_len=4, speculative_model="draft"),
            id="dspark-standalone",
        ),
    ],
)
def test_validate_recurrent_spec_config_accepts_supported(spec_config) -> None:
    from tensorrt_llm._torch.speculative.utils import validate_recurrent_spec_config

    validate_recurrent_spec_config(spec_config)


def test_validate_recurrent_spec_config_accepts_ngram_when_manager_declares_it() -> None:
    from tensorrt_llm._torch.speculative.utils import validate_recurrent_spec_config

    validate_recurrent_spec_config(
        NGramDecodingConfig(max_draft_len=4),
        supported_host_drafter_modes=frozenset({"NGRAM"}),
    )


@pytest.mark.parametrize(
    "pretrained_cfg",
    [
        pytest.param(_qwen3_next_config(), id="qwen3-next"),
        pytest.param(_nemotron_h_config(), id="nemotron-h"),
    ],
)
@pytest.mark.parametrize(
    "spec_config,use_v2",
    [
        pytest.param(
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"), True, id="pard-k4"
        ),
        pytest.param(
            PARDDecodingConfig(max_draft_len=1, speculative_model="draft"), True, id="pard-k1"
        ),
        pytest.param(
            DraftTargetDecodingConfig(max_draft_len=4, speculative_model="draft"),
            True,
            id="draft-target",
        ),
        pytest.param(_eagle3_dynamic_tree_config(), True, id="eagle3-dynamic-tree"),
        pytest.param(
            _eagle3_mismatched_linear_width_config(), True, id="eagle3-linear-width-mismatch"
        ),
        pytest.param(NGramDecodingConfig(max_draft_len=4), True, id="ngram-v2"),
        pytest.param(NGramDecodingConfig(max_draft_len=4), False, id="ngram-v1-cpp"),
        pytest.param(
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            True,
            id="user-provided",
        ),
    ],
)
def test_model_loader_rejects_incompatible_recurrent_spec_before_weight_load(
    monkeypatch: pytest.MonkeyPatch, pretrained_cfg, spec_config, use_v2: bool
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    with pytest.raises(UnsupportedError):
        _run_model_loader_validation(monkeypatch, pretrained_cfg, spec_config, use_v2=use_v2)


@pytest.mark.parametrize(
    "pretrained_cfg,spec_config,use_v2,env_vars",
    [
        pytest.param(
            _llama_config(),
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            True,
            {},
            id="llama-pard",
        ),
        pytest.param(
            _qwen3_next_config(["full_attention", "full_attention"]),
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            True,
            {},
            id="qwen3-next-zero-gdn-pard",
        ),
        pytest.param(
            _qwen3_next_config(),
            SADecodingConfig(max_draft_len=4),
            True,
            {},
            id="qwen3-next-sa",
        ),
        pytest.param(
            _qwen3_next_config(),
            SaveHiddenStatesDecodingConfig(output_directory="/tmp/hs"),
            True,
            {},
            id="qwen3-next-save-state",
        ),
        pytest.param(
            _qwen3_next_config(),
            NGramDecodingConfig(max_draft_len=4),
            False,
            {"TRTLLM_USE_PY_MAMBA": "1"},
            id="qwen3-next-ngram-v1-mixed",
        ),
        pytest.param(
            _nemotron_h_config(),
            _mtp_dynamic_tree_config(),
            True,
            {},
            id="nemotron-h-mtp-dynamic-tree",
        ),
        pytest.param(
            _qwen3_next_config(),
            _mtp_dynamic_tree_chain_config(),
            True,
            {},
            id="qwen3-next-mtp-dynamic-tree-topk1-chain",
        ),
        pytest.param(
            _qwen3_next_config(),
            MTPDecodingConfig(
                max_draft_len=1,
                use_dynamic_tree=True,
                dynamic_tree_max_topK=2,
                max_total_draft_tokens=1,
            ),
            True,
            {},
            id="qwen3-next-mtp-dynamic-tree-budget1",
        ),
    ],
)
def test_model_loader_allows_compatible_configs(
    monkeypatch: pytest.MonkeyPatch,
    pretrained_cfg,
    spec_config,
    use_v2: bool,
    env_vars: dict[str, str],
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    resolved = _run_model_loader_validation(monkeypatch, pretrained_cfg, spec_config, use_v2=use_v2)
    assert resolved.pretrained_config is pretrained_cfg


@pytest.mark.parametrize(
    "spec_config",
    [
        pytest.param(_mtp_dynamic_tree_config(), id="topk2-depth2-budget4"),
        pytest.param(
            MTPDecodingConfig(
                max_draft_len=1,
                use_dynamic_tree=True,
                dynamic_tree_max_topK=2,
                max_total_draft_tokens=2,
            ),
            id="topk2-depth1-budget2",
        ),
        pytest.param(
            MTPDecodingConfig(
                max_draft_len=2,
                use_dynamic_tree=True,
                dynamic_tree_max_topK=2,
                max_total_draft_tokens=2,
            ),
            id="topk2-depth2-budget2",
        ),
    ],
)
def test_model_loader_rejects_mtp_dynamic_tree_on_gdn(
    monkeypatch: pytest.MonkeyPatch, spec_config
) -> None:
    with pytest.raises(UnsupportedError, match="MTPEagleDynamicTreeWorker"):
        _run_model_loader_validation(monkeypatch, _qwen3_next_config(), spec_config, use_v2=True)


@pytest.mark.parametrize(
    "spec_config,expected_worker",
    [
        pytest.param(
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            "PARDWorker",
            id="pard-k4",
        ),
        pytest.param(
            _eagle3_dynamic_tree_config(),
            "Eagle3OneModelDynamicTreeWorker",
            id="eagle3-dynamic-tree",
        ),
        pytest.param(
            _mtp_dynamic_tree_config(),
            "MTPEagleDynamicTreeWorker",
            id="mtp-dynamic-tree-gdn",
        ),
        pytest.param(
            _eagle3_mismatched_linear_width_config(),
            "requires 3 tokens per generation step, got 5",
            id="eagle3-linear-width-mismatch",
        ),
    ],
)
def test_spec_dec_one_engine_rejects_incompatible_target_spec(
    spec_config, expected_worker: str
) -> None:
    model_cfg = ModelConfig(pretrained_config=_qwen3_next_config(), spec_config=spec_config)
    with pytest.raises(UnsupportedError, match=expected_worker):
        SpecDecOneEngineForCausalLM(nn.Module(), model_cfg)


def test_spec_dec_one_engine_rejects_recurrent_external_draft_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_config = PARDDecodingConfig(max_draft_len=4, speculative_model="qwen3-next-draft")
    target_cfg = ModelConfig(pretrained_config=_llama_config(), spec_config=spec_config)
    draft_cfg = ModelConfig(pretrained_config=_qwen3_next_config(), spec_config=None)
    monkeypatch.setattr(
        modeling_speculative.ModelConfig,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: draft_cfg),
    )
    get_draft_called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal get_draft_called
        get_draft_called = True
        raise AssertionError("get_draft_model should not be called")

    monkeypatch.setattr(modeling_speculative, "get_draft_model", _fail_if_called)
    with pytest.raises(UnsupportedError, match="recurrent-state draft model"):
        SpecDecOneEngineForCausalLM(nn.Module(), target_cfg)
    assert not get_draft_called


@pytest.mark.parametrize(
    "spec_config",
    [
        pytest.param(PARDDecodingConfig(max_draft_len=4, speculative_model="draft"), id="pard-k4"),
        pytest.param(PARDDecodingConfig(max_draft_len=1, speculative_model="draft"), id="pard-k1"),
        pytest.param(
            DraftTargetDecodingConfig(max_draft_len=4, speculative_model="draft"),
            id="draft-target",
        ),
        pytest.param(_eagle3_dynamic_tree_config(), id="eagle3-dynamic-tree"),
        pytest.param(NGramDecodingConfig(max_draft_len=4), id="ngram"),
        pytest.param(
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            id="user-provided",
        ),
    ],
)
@pytest.mark.parametrize(
    "mapping",
    [
        pytest.param(Mapping(world_size=1, tp_size=1, pp_size=1), id="pp1"),
        pytest.param(Mapping(world_size=2, rank=1, tp_size=1, pp_size=2), id="pp2-rank1-attn-only"),
    ],
)
def test_mamba_hybrid_cache_manager_v2_init_rejects_before_allocation(
    spec_config, mapping: Mapping
) -> None:
    params = MambaKVCacheParams(
        state_size=16,
        conv_kernel=4,
        num_heads=8,
        n_groups=1,
        head_dim=16,
        mamba_layer_mask=[True, False],
        target_full_attention_layer_mask=[False, True],
        num_mamba_layers=1,
        num_draft_layers=0,
        dtype=torch.float16,
        mamba_ssm_cache_dtype=torch.float16,
    )
    with pytest.raises(UnsupportedError):
        MambaHybridCacheManagerV2(
            mamba_params=params,
            kv_cache_config=KvCacheConfig(),
            kv_cache_type=CacheTypeCpp.SELF,
            num_kv_heads=1,
            head_dim=16,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            mapping=mapping,
            spec_config=spec_config,
        )


@pytest.mark.parametrize(
    "manager_cls,spec_config",
    [
        pytest.param(
            MixedMambaHybridCacheManager,
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            id="v1-mixed-pard",
        ),
        pytest.param(
            MixedMambaHybridCacheManager,
            _eagle3_dynamic_tree_config(),
            id="v1-mixed-eagle3-dynamic-tree",
        ),
        pytest.param(
            MixedMambaHybridCacheManager,
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            id="v1-mixed-user-provided",
        ),
        pytest.param(
            CppMambaHybridCacheManager,
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            id="v1-cpp-pard",
        ),
        pytest.param(
            CppMambaHybridCacheManager,
            NGramDecodingConfig(max_draft_len=4),
            id="v1-cpp-ngram",
        ),
        pytest.param(
            CppMambaHybridCacheManager,
            _mtp_dynamic_tree_config(),
            id="v1-cpp-qwen3-next-mtp-tree",
        ),
    ],
)
def test_legacy_mamba_hybrid_managers_reject_incompatible_spec(manager_cls, spec_config) -> None:
    with pytest.raises(UnsupportedError):
        manager_cls(
            mamba_d_state=16,
            mamba_d_conv=4,
            mamba_num_heads=8,
            mamba_n_groups=1,
            mamba_head_dim=16,
            mamba_num_layers=1,
            mamba_layer_mask=[True, False],
            mamba_cache_dtype=torch.float16,
            mamba_ssm_cache_dtype=torch.float16,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            kv_cache_type=CacheTypeCpp.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=16,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
            layer_mask=[False, True],
            model_type="qwen3_next",
            spec_config=spec_config,
        )
