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
from tensorrt_llm._torch.models.checkpoints import memory_init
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
    modeling_v2_target: type | None = None,
) -> ModelConfig:
    llm_args = TorchLlmArgs(
        model="dummy",
        speculative_config=spec_config,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=use_v2,
            enable_block_reuse=False,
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
        lambda cfg, args: modeling_v2_target,
    )
    return loader._load_and_validate_config("dummy", checkpoint_loader)


@pytest.mark.parametrize(
    "spec_config,model_config,expected_cls",
    [
        (MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True), None, MTPWorker),
        (MTPDecodingConfig(max_draft_len=2), None, MTPEagleWorker),
        (_mtp_dynamic_tree_config(), None, MTPEagleDynamicTreeWorker),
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
    "spec_config,expected_match",
    [
        pytest.param(
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            "PARDWorker does not commit accepted recurrent state",
            id="pard-k4",
        ),
        pytest.param(
            PARDDecodingConfig(max_draft_len=1, speculative_model="draft"),
            "PARDWorker does not commit accepted recurrent state",
            id="pard-k1",
        ),
        pytest.param(
            DraftTargetDecodingConfig(max_draft_len=4, speculative_model="draft"),
            "DraftTargetOneModelWorker does not commit accepted recurrent state",
            id="draft-target",
        ),
        pytest.param(
            _embedded_dspark_config(max_draft_len=4),
            "DSv4DSparkWorker does not commit accepted recurrent state",
            id="dspark-embedded",
        ),
        pytest.param(
            _eagle3_dynamic_tree_config(),
            "Eagle3OneModelDynamicTreeWorker does not commit accepted recurrent state",
            id="eagle3-dynamic-tree",
        ),
        pytest.param(
            _eagle3_mismatched_linear_width_config(),
            "requires 3 tokens per generation step, got 5",
            id="eagle3-linear-width-mismatch",
        ),
        pytest.param(
            MTPDecodingConfig(
                max_draft_len=2,
                use_mtp_vanilla=True,
                use_dynamic_tree=True,
                dynamic_tree_max_topK=2,
            ),
            "requires 3 tokens per generation step, got 5",
            id="mtp-vanilla-dynamic-tree-width-mismatch",
        ),
        pytest.param(
            NGramDecodingConfig(max_draft_len=4),
            "host-drafter speculative decoding mode 'NGram'",
            id="ngram-default",
        ),
        pytest.param(
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            "host-drafter speculative decoding mode 'User_Provided'",
            id="user-provided",
        ),
    ],
)
def test_validate_recurrent_spec_config_rejects_unsupported(
    spec_config, expected_match: str
) -> None:
    from tensorrt_llm._torch.speculative.utils import validate_recurrent_spec_config

    with pytest.raises(UnsupportedError, match=expected_match):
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


def test_get_spec_worker_validates_standalone_dspark_override_on_recurrent_target() -> None:
    from tensorrt_llm._torch.speculative.utils import get_spec_worker

    class _CommittingDSpark(DSparkWorker):
        commits_recurrent_base_state = True

    class _NonCommittingDSpark(DSparkWorker):
        commits_recurrent_base_state = False

    spec_config = DSparkDecodingConfig(max_draft_len=4, speculative_model="draft")
    recurrent_cfg = ModelConfig(pretrained_config=_qwen3_next_config(), spec_config=spec_config)
    dense_cfg = ModelConfig(pretrained_config=_llama_config(), spec_config=spec_config)
    mapping = Mapping()

    with pytest.raises(
        UnsupportedError,
        match="_NonCommittingDSpark does not commit accepted recurrent state",
    ):
        get_spec_worker(
            spec_config,
            recurrent_cfg,
            mapping,
            standalone_dspark_worker_cls=_NonCommittingDSpark,
        )

    assert (
        type(
            get_spec_worker(
                spec_config,
                recurrent_cfg,
                mapping,
                standalone_dspark_worker_cls=_CommittingDSpark,
            )
        )
        is _CommittingDSpark
    )
    assert (
        type(
            get_spec_worker(
                spec_config,
                dense_cfg,
                mapping,
                standalone_dspark_worker_cls=_NonCommittingDSpark,
            )
        )
        is _NonCommittingDSpark
    )

    embedded_spec = _embedded_dspark_config(max_draft_len=4)
    embedded_spec.use_ancestral_draft_sampling = True
    with pytest.raises(ValueError, match="use_ancestral_draft_sampling"):
        get_spec_worker(
            embedded_spec,
            recurrent_cfg,
            mapping,
            standalone_dspark_worker_cls=_CommittingDSpark,
        )


@pytest.mark.parametrize(
    "pretrained_cfg,spec_config,use_v2,expected_match",
    [
        pytest.param(
            _qwen3_next_config(),
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            True,
            "PARDWorker does not commit accepted recurrent state",
            id="qwen3-next-pard-k4",
        ),
        pytest.param(
            _qwen3_next_config(),
            PARDDecodingConfig(max_draft_len=1, speculative_model="draft"),
            True,
            "PARDWorker does not commit accepted recurrent state",
            id="qwen3-next-pard-k1",
        ),
        pytest.param(
            _nemotron_h_config(),
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            True,
            "PARDWorker does not commit accepted recurrent state",
            id="nemotron-h-pard-k4",
        ),
        pytest.param(
            _qwen3_next_config(),
            DraftTargetDecodingConfig(max_draft_len=4, speculative_model="draft"),
            True,
            "DraftTargetOneModelWorker does not commit accepted recurrent state",
            id="qwen3-next-draft-target",
        ),
        pytest.param(
            _qwen3_next_config(),
            _eagle3_dynamic_tree_config(),
            True,
            "Eagle3OneModelDynamicTreeWorker does not commit accepted recurrent state",
            id="qwen3-next-eagle3-dynamic-tree",
        ),
        pytest.param(
            _qwen3_next_config(),
            _eagle3_mismatched_linear_width_config(),
            True,
            "requires 3 tokens per generation step, got 5",
            id="qwen3-next-eagle3-linear-width-mismatch",
        ),
        pytest.param(
            _qwen3_next_config(),
            NGramDecodingConfig(max_draft_len=4),
            True,
            "host-drafter speculative decoding mode 'NGram'",
            id="qwen3-next-ngram-v2",
        ),
        pytest.param(
            _qwen3_next_config(),
            NGramDecodingConfig(max_draft_len=4),
            False,
            "host-drafter speculative decoding mode 'NGram'",
            id="qwen3-next-ngram-v1-cpp",
        ),
        pytest.param(
            _qwen3_next_config(),
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            True,
            "host-drafter speculative decoding mode 'User_Provided'",
            id="qwen3-next-user-provided",
        ),
    ],
)
def test_model_loader_rejects_incompatible_recurrent_spec_before_weight_load(
    monkeypatch: pytest.MonkeyPatch,
    pretrained_cfg,
    spec_config,
    use_v2: bool,
    expected_match: str,
) -> None:
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    with pytest.raises(UnsupportedError, match=expected_match):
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
    with pytest.raises(UnsupportedError, match="MTPEagleDynamicTreeWorker.*branching tree"):
        _run_model_loader_validation(monkeypatch, _qwen3_next_config(), spec_config, use_v2=True)


@pytest.mark.parametrize(
    "spec_config,expected_match",
    [
        pytest.param(
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            "PARDWorker",
            id="pard-k4",
        ),
        pytest.param(
            _mtp_dynamic_tree_config(),
            "MTPEagleDynamicTreeWorker.*branching tree",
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
    spec_config, expected_match: str
) -> None:
    model_cfg = ModelConfig(pretrained_config=_qwen3_next_config(), spec_config=spec_config)
    with pytest.raises(UnsupportedError, match=expected_match):
        SpecDecOneEngineForCausalLM(nn.Module(), model_cfg)


def test_spec_dec_one_engine_allows_nemotron_h_mtp_dynamic_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ValidationPassed(RuntimeError):
        pass

    model_cfg = ModelConfig(
        pretrained_config=_nemotron_h_config(),
        spec_config=_mtp_dynamic_tree_config(),
    )

    def _sentinel_get_draft_model(*args, **kwargs):
        raise _ValidationPassed("reached draft model construction")

    monkeypatch.setattr(modeling_speculative, "get_draft_model", _sentinel_get_draft_model)
    with pytest.raises(_ValidationPassed):
        SpecDecOneEngineForCausalLM(nn.Module(), model_cfg)


def test_modeling_v2_target_override_admits_branching_mtp_dynamic_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.models.modeling_utils import resolve_recurrent_kv_cache_manager_cls
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
    from tensorrt_llm._torch.recurrent_state_spec import (
        LayerKind,
        LayerStateSpec,
        RecurrentStateSpec,
    )

    class _TreeTargetOverride:
        @staticmethod
        def get_recurrent_state_spec(
            pretrained_config: object, *, quant_config: object = None
        ) -> RecurrentStateSpec:
            return RecurrentStateSpec(layers=(LayerStateSpec(kind=LayerKind.RECURRENT),))

        @staticmethod
        def get_recurrent_kv_cache_manager_cls(pretrained_config: object) -> type:
            return NemotronHybridCacheManager

    pretrained_cfg = _llama_config()
    assert resolve_recurrent_kv_cache_manager_cls(pretrained_cfg) is None
    spec_config = _mtp_dynamic_tree_config()

    resolved = _run_model_loader_validation(
        monkeypatch,
        pretrained_cfg,
        spec_config,
        use_v2=True,
        modeling_v2_target=_TreeTargetOverride,
    )
    assert resolved.modeling_v2_target is _TreeTargetOverride

    class _ValidationPassed(RuntimeError):
        pass

    model_cfg = ModelConfig(
        pretrained_config=pretrained_cfg,
        spec_config=spec_config,
        modeling_v2_target=_TreeTargetOverride,
    )
    monkeypatch.setattr(
        modeling_speculative,
        "get_draft_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(_ValidationPassed("reached draft init")),
    )
    with pytest.raises(_ValidationPassed):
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

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("get_draft_model should not be called")

    monkeypatch.setattr(modeling_speculative, "get_draft_model", _fail_if_called)
    with pytest.raises(UnsupportedError, match="recurrent-state draft model"):
        SpecDecOneEngineForCausalLM(nn.Module(), target_cfg)


def test_create_model_with_meta_tensors_propagates_unsupported_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _raise_unsupported(cfg):
        nonlocal calls
        calls += 1
        raise UnsupportedError("unsupported speculative config")

    monkeypatch.setattr(memory_init.AutoModelForCausalLM, "from_config", _raise_unsupported)
    with pytest.raises(UnsupportedError, match="unsupported speculative config"):
        memory_init.create_model_with_meta_tensors(ModelConfig(pretrained_config=_llama_config()))
    assert calls == 1


@pytest.mark.parametrize(
    "spec_config,mapping,expected_match",
    [
        pytest.param(
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            Mapping(world_size=1, tp_size=1, pp_size=1),
            "MambaHybridCacheManagerV2 does not support.*PARDWorker",
            id="pard-k4-pp1",
        ),
        pytest.param(
            _eagle3_dynamic_tree_config(),
            Mapping(world_size=1, tp_size=1, pp_size=1),
            "MambaHybridCacheManagerV2 does not support.*Eagle3OneModelDynamicTreeWorker",
            id="eagle3-dynamic-tree-pp1",
        ),
        pytest.param(
            NGramDecodingConfig(max_draft_len=4),
            Mapping(world_size=1, tp_size=1, pp_size=1),
            "MambaHybridCacheManagerV2 does not support host-drafter.*NGram",
            id="ngram-pp1",
        ),
        pytest.param(
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            Mapping(world_size=2, rank=1, tp_size=1, pp_size=2),
            "MambaHybridCacheManagerV2 does not support.*PARDWorker",
            id="pard-k4-pp2-rank1-attn-only",
        ),
    ],
)
def test_mamba_hybrid_cache_manager_v2_init_rejects_before_allocation(
    spec_config, mapping: Mapping, expected_match: str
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
    with pytest.raises(UnsupportedError, match=expected_match):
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
    "manager_cls,spec_config,expected_match",
    [
        pytest.param(
            MixedMambaHybridCacheManager,
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            "MixedMambaHybridCacheManager does not support.*PARDWorker",
            id="v1-mixed-pard",
        ),
        pytest.param(
            MixedMambaHybridCacheManager,
            UserProvidedDecodingConfig(max_draft_len=4, drafter=_dummy_drafter()),
            "MixedMambaHybridCacheManager does not support host-drafter.*User_Provided",
            id="v1-mixed-user-provided",
        ),
        pytest.param(
            CppMambaHybridCacheManager,
            PARDDecodingConfig(max_draft_len=4, speculative_model="draft"),
            "CppMambaHybridCacheManager does not support.*PARDWorker",
            id="v1-cpp-pard",
        ),
        pytest.param(
            CppMambaHybridCacheManager,
            NGramDecodingConfig(max_draft_len=4),
            "CppMambaHybridCacheManager does not support host-drafter.*NGram",
            id="v1-cpp-ngram",
        ),
    ],
)
def test_legacy_mamba_hybrid_managers_reject_incompatible_spec(
    manager_cls, spec_config, expected_match: str
) -> None:
    with pytest.raises(UnsupportedError, match=expected_match):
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
