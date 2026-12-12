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
"""Unit tests for the declarative recurrent-state speculative decoding contract."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
    Glm5NextCacheManager,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM
from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForCausalLM
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaStateLayout
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.model_loader import validate_recurrent_spec_config
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    SpeculativeAcceptanceCapabilities,
    SpeculativeAcceptancePhase,
)
from tensorrt_llm._torch.recurrent_state_spec import LayerKind, LayerStateSpec, RecurrentStateSpec
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.draft_target import DraftTargetOneModelWorker
from tensorrt_llm._torch.speculative.dspark import DSparkWorker, DSv4DSparkWorker
from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker, MTPEagleWorker
from tensorrt_llm._torch.speculative.eagle3_dynamic_tree import Eagle3OneModelDynamicTreeWorker
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode, SpecWorkerBase
from tensorrt_llm._torch.speculative.mtp import MTPWorker
from tensorrt_llm._torch.speculative.mtp_dynamic_tree import MTPEagleDynamicTreeWorker
from tensorrt_llm._torch.speculative.pard import PARDWorker
from tensorrt_llm._torch.speculative.sa_worker import SAWorker
from tensorrt_llm._torch.speculative.utils import resolve_spec_worker_cls
from tensorrt_llm.bindings import DataType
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
    UserProvidedDecodingConfig,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_TEXT_MODELS = {
    "nemotron": ("NemotronHForCausalLM", "nemotron_h"),
    "gdn": ("Qwen3_5MoeForCausalLM", "qwen3_5_moe"),
    "qwen4": ("Qwen4ExpForCausalLM", "qwen4_exp_text"),
    "kimi": ("KimiLinearForCausalLM", "kimi_linear"),
    "glm": ("Glm5NextForCausalLM", "glm5_next_text"),
}

_WRAPPERS = {
    "NemotronH_Nano_VL_V2": (
        "nemotron",
        "NemotronHForCausalLM",
        "llm_config",
        "NemotronH_Nano_VL_V2",
    ),
    "Qwen3_5MoeForConditionalGeneration": (
        "gdn",
        "Qwen3_5MoeForCausalLM",
        "text_config",
        "qwen3_5_moe",
    ),
    "MiniCPMV4_6ForConditionalGeneration": (
        "gdn",
        "Qwen3_5ForCausalLM",
        "text_config",
        "minicpmv4_6",
    ),
    "Qwen4ExpForConditionalGeneration": (
        "qwen4",
        "Qwen4ExpForCausalLM",
        "text_config",
        "qwen4_exp",
    ),
    "KimiK3ForConditionalGeneration": (
        "kimi",
        "KimiLinearForCausalLM",
        "text_config",
        "kimi_k3",
    ),
    "Glm5NextForConditionalGeneration": (
        "glm",
        "Glm5NextForCausalLM",
        "text_config",
        "glm5_next",
    ),
}

_ALL_CONCRETE_WORKERS = (
    MTPWorker,
    MTPEagleWorker,
    Eagle3OneModelWorker,
    Eagle3OneModelDynamicTreeWorker,
    MTPEagleDynamicTreeWorker,
    DFlashWorker,
    DSparkWorker,
    SAWorker,
    PARDWorker,
    DraftTargetOneModelWorker,
    DSv4DSparkWorker,
    DSv41DSparkWorker,
)

# Expected startup validation outcome for V2 managers (with KDA replay available).
_V2_ALLOWED_KINDS: dict[str, set[str]] = {
    "nemotron": {
        "none",
        "mtp_vanilla",
        "mtp_vanilla_tree_flag",
        "mtp_eagle_linear",
        "mtp_eagle_tree",
        "eagle3_linear",
        "eagle3_tree_topk1",
        "sa",
        "dflash",
        "dspark_standalone",
        "save_hidden_states",
    },
    "gdn": {
        "none",
        "mtp_vanilla",
        "mtp_vanilla_tree_flag",
        "mtp_eagle_linear",
        "eagle3_linear",
        "eagle3_tree_topk1",
        "sa",
        "dflash",
        "dspark_standalone",
        "save_hidden_states",
    },
    "qwen4": {
        "none",
        "mtp_vanilla",
        "mtp_vanilla_tree_flag",
        "mtp_eagle_linear",
    },
    "kimi": {
        "none",
        "sa",
        "dflash",
        "dspark_standalone",
    },
    "glm": {
        "none",
        "mtp_vanilla",
        "mtp_vanilla_tree_flag",
        "mtp_eagle_linear",
        "eagle3_linear",
        "eagle3_tree_topk1",
        "sa",
        "dflash",
        "dspark_standalone",
        "ngram",
        "save_hidden_states",
    },
}

_ALL_SPEC_KINDS = [
    "none",
    "mtp_vanilla",
    "mtp_vanilla_tree_flag",
    "mtp_eagle_linear",
    "mtp_eagle_tree",
    "eagle3_linear",
    "eagle3_tree_topk1",
    "eagle3_tree",
    "sa",
    "dflash",
    "dspark_standalone",
    "dspark_embedded",
    "pard",
    "draft_target",
    "ngram",
    "user_provided",
    "save_hidden_states",
]


def _text_config(
    family: str, *, recurrent: bool = True, architecture: str | None = None
) -> SimpleNamespace:
    default_arch, model_type = _TEXT_MODELS[family]
    cfg = SimpleNamespace(
        architectures=[architecture or default_arch],
        model_type=model_type,
        vocab_size=1024,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        dtype=torch.bfloat16,
        torch_dtype=torch.bfloat16,
    )
    if family == "nemotron":
        cfg.hybrid_override_pattern = "M*M*" if recurrent else "****"
        cfg.ssm_state_size, cfg.conv_kernel = 16, 4
        cfg.mamba_num_heads, cfg.n_groups, cfg.mamba_head_dim = 4, 1, 8
    elif family in ("gdn", "qwen4"):
        cfg.layer_types = (
            ["linear_attention", "full_attention"] * 2 if recurrent else ["full_attention"] * 4
        )
        cfg.linear_key_head_dim, cfg.linear_conv_kernel_dim = 8, 4
        cfg.linear_num_value_heads, cfg.linear_num_key_heads = 4, 1
        cfg.linear_value_head_dim = 8
        if family == "qwen4":
            cfg.ple_layer_ids = [1] if recurrent else []
            cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.hc_count = 2, 3, 1
    else:
        cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.index_head_dim = 32, 8, 16
        cfg.linear_attn_config = {
            "head_dim": 8,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3] if recurrent else [],
            "full_attn_layers": [2, 4] if recurrent else [1, 2, 3, 4],
        }
        cfg.layer_types = (
            ["linear_attention", "deepseek_sparse_attention"] * 2
            if recurrent
            else ["deepseek_sparse_attention"] * 4
        )
    return cfg


def _wrapper_config(architecture: str) -> SimpleNamespace:
    family, text_arch, field, model_type = _WRAPPERS[architecture]
    text_cfg = _text_config(family, architecture=text_arch)
    return SimpleNamespace(
        architectures=[architecture],
        model_type=model_type,
        dtype=text_cfg.dtype,
        torch_dtype=text_cfg.torch_dtype,
        **{field: text_cfg},
    )


def _llama_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        vocab_size=1024,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        dtype=torch.bfloat16,
        torch_dtype=torch.bfloat16,
    )


def _embedded_dspark() -> DSparkDecodingConfig:
    cfg = DSparkDecodingConfig(max_draft_len=2, speculative_model="embedded-draft")
    cfg.__dict__["draft_is_embedded_in_target"] = True
    return cfg


def _standalone_dspark() -> DSparkDecodingConfig:
    cfg = DSparkDecodingConfig(max_draft_len=2, speculative_model="standalone-draft")
    cfg.__dict__["draft_is_embedded_in_target"] = False
    return cfg


def _make_spec_config(kind: str, tmp_path):
    if kind == "none":
        return None
    if kind == "mtp_vanilla":
        return MTPDecodingConfig(max_draft_len=2, use_mtp_vanilla=True)
    if kind == "mtp_vanilla_tree_flag":
        return MTPDecodingConfig(
            max_draft_len=2,
            use_mtp_vanilla=True,
            use_dynamic_tree=True,
            dynamic_tree_max_topK=2,
            max_total_draft_tokens=4,
        )
    if kind == "mtp_eagle_linear":
        return MTPDecodingConfig(max_draft_len=2)
    if kind == "mtp_eagle_tree":
        return MTPDecodingConfig(
            max_draft_len=2,
            use_dynamic_tree=True,
            dynamic_tree_max_topK=2,
            max_total_draft_tokens=4,
        )
    if kind == "eagle3_linear":
        return Eagle3DecodingConfig(max_draft_len=2, speculative_model="draft")
    if kind == "eagle3_tree_topk1":
        return Eagle3DecodingConfig(
            max_draft_len=2,
            speculative_model="draft",
            use_dynamic_tree=True,
            dynamic_tree_max_topK=1,
            max_total_draft_tokens=2,
        )
    if kind == "eagle3_tree":
        return Eagle3DecodingConfig(
            max_draft_len=2,
            speculative_model="draft",
            use_dynamic_tree=True,
            dynamic_tree_max_topK=2,
            max_total_draft_tokens=4,
        )
    if kind == "sa":
        return SADecodingConfig(max_draft_len=2)
    if kind == "dflash":
        return DFlashDecodingConfig(max_draft_len=2, speculative_model="draft")
    if kind == "dspark_standalone":
        return _standalone_dspark()
    if kind == "dspark_embedded":
        return _embedded_dspark()
    if kind == "pard":
        return PARDDecodingConfig(max_draft_len=2, speculative_model="draft")
    if kind == "draft_target":
        return DraftTargetDecodingConfig(max_draft_len=2, speculative_model="draft")
    if kind == "ngram":
        return NGramDecodingConfig(max_draft_len=2, max_matching_ngram_size=2)
    if kind == "user_provided":
        return UserProvidedDecodingConfig(max_draft_len=2, drafter=object())
    if kind == "save_hidden_states":
        return SaveHiddenStatesDecodingConfig(output_directory=str(tmp_path / "hidden"))
    raise AssertionError(f"Unknown spec kind: {kind}")


def _model_config(pretrained_config: object, spec_config: object) -> ModelConfig:
    return ModelConfig(
        pretrained_config=pretrained_config,
        spec_config=spec_config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
    )


def _llm_args(*, use_kv_cache_manager_v2: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=use_kv_cache_manager_v2),
        cache_transceiver_config=None,
    )


def _minimal_mamba_params() -> MambaKVCacheParams:
    return MambaKVCacheParams(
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
        mamba_ssm_cache_dtype=torch.float32,
    )


def _minimal_state_layout(spec_config: object) -> MambaStateLayout:
    return MambaStateLayout(
        layer_mask=(True, True),
        pp_layers=(0, 1),
        mamba_pp_layers=(0, 1),
        conv_state_shape=(24, 3),
        ssm_state_shape=(4, 8, 8),
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=torch.float32,
        n_groups_per_rank=1,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        max_batch_size=2,
        state_index_capacity=4,
        slot_capacity=4,
        spec_config=spec_config,
        conv_section_dims=(8, 8, 8),
        conv_state_layout="q_k_v",
    )


def _worker_emitted_acceptance_via_ast(
    worker_cls: type[SpecWorkerBase],
) -> tuple[set[SpeculativeAcceptancePhase], bool]:
    """Collect commit phases and whether ``leaf_positions`` is supplied in ``_forward_impl``."""
    phases: set[SpeculativeAcceptancePhase] = set()
    provides_leaf_positions = False
    visited: set[type] = set()
    queue: list[type] = [worker_cls]
    while queue:
        cls = queue.pop(0)
        if cls in visited or cls is SpecWorkerBase:
            continue
        visited.add(cls)
        fn = cls.__dict__.get("_forward_impl")
        if fn is None:
            for base in cls.__bases__:
                if issubclass(base, SpecWorkerBase):
                    queue.append(base)
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        calls_super = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "SpeculativeAcceptance":
                for kw in node.keywords:
                    if kw.arg == "leaf_positions" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is None
                    ):
                        provides_leaf_positions = True
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr == "_commit_accepted_base_state":
                    phases.add(SpeculativeAcceptancePhase.BASE_STATE)
                elif node.func.attr == "_commit_accepted_auxiliary_state":
                    phases.add(SpeculativeAcceptancePhase.AUXILIARY_STATE)
                elif (
                    node.func.attr == "_forward_impl"
                    and isinstance(node.func.value, ast.Call)
                    and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id == "super"
                ):
                    calls_super = True
        if calls_super:
            for base in cls.__bases__:
                if issubclass(base, SpecWorkerBase):
                    queue.append(base)
    return phases, provides_leaf_positions


@pytest.mark.parametrize("worker_cls", _ALL_CONCRETE_WORKERS, ids=lambda c: c.__name__)
def test_worker_declared_acceptance_capabilities_match_forward_impl(
    worker_cls: type[SpecWorkerBase],
) -> None:
    """Every concrete worker's declared acceptance phases and leaf positions match its forward."""
    emitted_phases, provides_leaf_positions = _worker_emitted_acceptance_via_ast(worker_cls)
    caps = worker_cls.acceptance_capabilities
    assert caps.phases == frozenset(emitted_phases)
    assert caps.provides_leaf_positions is provides_leaf_positions


def test_new_spec_worker_subclass_fails_closed_against_recurrent_managers(monkeypatch) -> None:
    """A newly added SpecWorkerBase subclass with default capabilities is rejected even on MTP."""

    class _UnwiredSpecWorker(SpecWorkerBase):
        def _forward_impl(self, *args, **kwargs):
            return {}

    assert _UnwiredSpecWorker.acceptance_capabilities == SpeculativeAcceptanceCapabilities()
    monkeypatch.setattr(
        "tensorrt_llm._torch.speculative.utils.resolve_spec_worker_cls",
        lambda spec_config, model_config=None: _UnwiredSpecWorker,
    )
    # Use a linear MTP config that every recurrent manager normally allows so the rejection
    # proves the patched _UnwiredSpecWorker declaration itself failed closed.
    spec_config = MTPDecodingConfig(max_draft_len=2)
    for manager_cls in (
        NemotronHybridCacheManager,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ):
        with pytest.raises(ValueError, match="_UnwiredSpecWorker"):
            manager_cls.validate_spec_config(spec_config)


def test_new_v2_manager_subclass_enforces_spec_contract_inside_init(tmp_path) -> None:
    """A new MambaHybridCacheManagerV2 subclass enforces the contract in __init__ before setup."""

    class _CustomRecurrentCacheManager(MambaHybridCacheManagerV2):
        def _initialize_spec_state(self):
            raise AssertionError("_initialize_spec_state must not run for invalid spec_config")

    mamba_params = _minimal_mamba_params()
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    for bad_kind in ("pard", "eagle3_tree", "mtp_eagle_tree", "ngram", "user_provided"):
        with pytest.raises(ValueError):
            _CustomRecurrentCacheManager(
                mamba_params=mamba_params,
                kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
                kv_cache_type=CacheTypeCpp.SELF,
                num_kv_heads=4,
                head_dim=8,
                tokens_per_block=32,
                max_seq_len=64,
                max_batch_size=2,
                mapping=mapping,
                dtype=DataType.HALF,
                spec_config=_make_spec_config(bad_kind, tmp_path),
            )


def test_v2_manager_draft_and_attention_only_pools_skip_the_spec_contract(tmp_path) -> None:
    """A draft pool, or a layout without recurrent layers, verifies no drafts on recurrent state."""

    class _SetupReached(Exception):
        pass

    class _SetupProbeManager(MambaHybridCacheManagerV2):
        def _initialize_spec_state(self):
            raise _SetupReached

    common = dict(
        mamba_params=_minimal_mamba_params(),
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=8,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        spec_config=_make_spec_config("pard", tmp_path),
    )
    with pytest.raises(ValueError, match="PARDWorker"):
        _SetupProbeManager(**common)
    with pytest.raises(_SetupReached):
        _SetupProbeManager(is_draft=True, **common)
    with pytest.raises(_SetupReached):
        _SetupProbeManager(mamba_layer_mask=[False, False], layer_mask=[True, True], **common)


def test_manager_validate_spec_config_fails_closed_on_invalid_mode_and_unmapped_worker(
    monkeypatch,
) -> None:
    """Invalid spec_dec_mode, unresolved non-one-engine mode, or unmapped worker raises ValueError."""
    bad_stub = SimpleNamespace(tokens_per_gen_step=3)
    with pytest.raises(ValueError, match="SpeculativeDecodingMode"):
        MambaHybridCacheManagerV2.validate_spec_config(bad_stub)
    with pytest.raises(ValueError, match="SpeculativeDecodingMode"):
        Qwen4ExpHybridCacheManager.validate_spec_config(bad_stub)
    with pytest.raises(ValueError, match="SpeculativeDecodingMode"):
        KimiLinearForCausalLM.validate_spec_config(bad_stub)

    auto_stub = SimpleNamespace(spec_dec_mode=SpeculativeDecodingMode.AUTO)
    with pytest.raises(ValueError, match="AUTO"):
        MambaHybridCacheManagerV2.validate_spec_config(auto_stub)

    monkeypatch.setattr(
        "tensorrt_llm._torch.speculative.utils.resolve_spec_worker_cls",
        lambda spec_config, model_config=None: None,
    )
    mtp_cfg = MTPDecodingConfig(max_draft_len=2)
    with pytest.raises(ValueError, match="no one-engine worker is registered"):
        MambaHybridCacheManagerV2.validate_spec_config(mtp_cfg)
    with pytest.raises(ValueError, match="no one-engine worker is registered"):
        Qwen4ExpHybridCacheManager.validate_spec_config(mtp_cfg)


def test_resolve_spec_worker_cls_invariants(tmp_path) -> None:
    """One-engine configs resolve to SpecWorkerBase subclasses; non-one-engine configs return None."""
    for kind in _ALL_SPEC_KINDS:
        cfg = _make_spec_config(kind, tmp_path)
        worker_cls = resolve_spec_worker_cls(cfg)
        if cfg is None or not cfg.spec_dec_mode.use_one_engine():
            assert worker_cls is None
        else:
            assert worker_cls is not None and issubclass(worker_cls, SpecWorkerBase)

    # Non-trivial edge dispatches that affect recurrent-state acceptance validation:
    assert resolve_spec_worker_cls(_make_spec_config("eagle3_tree_topk1", tmp_path)) is (
        Eagle3OneModelWorker
    )
    assert resolve_spec_worker_cls(_make_spec_config("mtp_vanilla_tree_flag", tmp_path)) is (
        MTPWorker
    )
    csa2_model_cfg = SimpleNamespace(sparse_attention_config=SimpleNamespace(algorithm="csa2"))
    assert resolve_spec_worker_cls(_embedded_dspark(), csa2_model_cfg) is DSv41DSparkWorker


@pytest.mark.parametrize("family", list(_TEXT_MODELS))
@pytest.mark.parametrize("spec_kind", _ALL_SPEC_KINDS)
def test_validate_recurrent_spec_config_v2_matrix(
    monkeypatch, tmp_path, family: str, spec_kind: str
) -> None:
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.kimi_kda.cache_manager.get_kda_replay_num_spec",
        lambda spec, *, manager_supports_replay: 2,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager.get_kda_replay_num_spec",
        lambda spec, *, manager_supports_replay: 2,
    )
    cfg = _model_config(_text_config(family), _make_spec_config(spec_kind, tmp_path))
    args = _llm_args(use_kv_cache_manager_v2=True)

    if spec_kind in _V2_ALLOWED_KINDS[family]:
        validate_recurrent_spec_config(cfg, args)
    else:
        with pytest.raises(ValueError):
            validate_recurrent_spec_config(cfg, args)


@pytest.mark.parametrize(
    "wrapper_arch, spec_kind, should_allow",
    [
        ("NemotronH_Nano_VL_V2", "mtp_eagle_tree", True),
        ("NemotronH_Nano_VL_V2", "eagle3_tree", False),
        ("Qwen3_5MoeForConditionalGeneration", "mtp_eagle_tree", False),
        ("MiniCPMV4_6ForConditionalGeneration", "mtp_eagle_tree", False),
        ("Qwen4ExpForConditionalGeneration", "mtp_eagle_linear", True),
        ("Qwen4ExpForConditionalGeneration", "sa", False),
        ("KimiK3ForConditionalGeneration", "dspark_standalone", True),
        ("KimiK3ForConditionalGeneration", "mtp_eagle_linear", False),
        ("Glm5NextForConditionalGeneration", "mtp_eagle_tree", False),
    ],
)
def test_validate_recurrent_spec_config_vlm_wrappers(
    tmp_path, wrapper_arch: str, spec_kind: str, should_allow: bool
) -> None:
    cfg = _model_config(_wrapper_config(wrapper_arch), _make_spec_config(spec_kind, tmp_path))
    if should_allow:
        validate_recurrent_spec_config(cfg, _llm_args(use_kv_cache_manager_v2=True))
    else:
        with pytest.raises(ValueError):
            validate_recurrent_spec_config(cfg, _llm_args(use_kv_cache_manager_v2=True))


@pytest.mark.parametrize("family", ["nemotron", "gdn"])
@pytest.mark.parametrize("spec_kind", ["ngram", "user_provided"])
def test_validate_recurrent_spec_config_leaves_v1_legacy_host_drafters_unchanged(
    tmp_path, family: str, spec_kind: str
) -> None:
    cfg = _model_config(_text_config(family), _make_spec_config(spec_kind, tmp_path))
    validate_recurrent_spec_config(cfg, _llm_args(use_kv_cache_manager_v2=False))


def test_validate_recurrent_spec_config_checks_the_qsa_manager_only_with_a_v2_cache(
    tmp_path,
) -> None:
    """QSA is served by its V2 sparse-attention manager; with a V1 cache the family manager is."""
    cfg = _model_config(_text_config("nemotron"), _make_spec_config("mtp_eagle_tree", tmp_path))
    cfg.sparse_attention_config = SimpleNamespace(algorithm="qsa")

    validate_recurrent_spec_config(cfg, _llm_args(use_kv_cache_manager_v2=False))
    with pytest.raises(ValueError, match="Qwen4ExpHybridCacheManager"):
        validate_recurrent_spec_config(cfg, _llm_args(use_kv_cache_manager_v2=True))


@pytest.mark.parametrize(
    "spec_kind",
    ["pard", "draft_target", "dspark_embedded", "eagle3_tree", "mtp_eagle_tree", "user_provided"],
)
def test_validate_recurrent_spec_config_ignores_non_recurrent_and_zero_mamba_models(
    tmp_path, spec_kind: str
) -> None:
    spec_config = _make_spec_config(spec_kind, tmp_path)
    args = _llm_args(use_kv_cache_manager_v2=True)
    validate_recurrent_spec_config(_model_config(_llama_config(), spec_config), args)
    # Architectures without model-level allowlists skip cache-manager checks when zero layers are recurrent.
    for family in ("nemotron", "gdn", "glm"):
        validate_recurrent_spec_config(
            _model_config(_text_config(family, recurrent=False), spec_config), args
        )
    # Architectures with unconditional model-level allowlists still fail fast before weight load.
    for family in ("qwen4", "kimi"):
        with pytest.raises(ValueError):
            validate_recurrent_spec_config(
                _model_config(_text_config(family, recurrent=False), spec_config), args
            )


def test_kimi_k3_init_raises_value_error_and_preserves_helix_mapping(monkeypatch, tmp_path) -> None:
    """Kimi K3 rejects unsupported spec modes with ValueError before Helix mutates model_config."""
    cfg = _text_config("kimi")
    cfg.num_experts = 4
    cfg.num_experts_per_tok = 2
    for bad_kind in ("mtp_eagle_linear", "eagle3_linear", "ngram", "pard", "dspark_embedded"):
        model_cfg = _model_config(cfg, _make_spec_config(bad_kind, tmp_path))
        with pytest.raises(ValueError, match="Kimi K3"):
            KimiLinearForCausalLM(model_cfg)

    for good_kind in ("none", "sa", "dflash", "dspark_standalone"):
        KimiLinearForCausalLM.validate_spec_config(_make_spec_config(good_kind, tmp_path), cfg)

    mapping = Mapping(world_size=8, rank=0, tp_size=4, cp_size=2)
    monkeypatch.setattr(type(mapping), "has_cp_helix", lambda self: True)
    helix_cfg = _text_config("kimi")
    helix_cfg.num_attention_heads = 96
    helix_cfg.linear_attn_config["num_heads"] = 96
    helix_cfg.num_experts = 896
    helix_cfg.num_experts_per_tok = 2
    helix_model_cfg = ModelConfig(
        pretrained_config=helix_cfg,
        spec_config=_embedded_dspark(),
        mapping=mapping,
    )
    with pytest.raises(ValueError, match="embedded DSpark"):
        KimiLinearForCausalLM(helix_model_cfg)
    assert helix_model_cfg.mapping is mapping
    assert not hasattr(helix_model_cfg, "_helix_mapping_with_cp")


def test_qwen4_exp_init_rejects_unsupported_spec_modes(tmp_path) -> None:
    """Qwen4ExpForCausalLM rejects unsupported spec modes before building submodules."""
    cfg = _text_config("qwen4")
    for bad_kind in ("mtp_eagle_tree", "eagle3_linear", "sa", "dflash", "pard", "ngram"):
        model_cfg = _model_config(cfg, _make_spec_config(bad_kind, tmp_path))
        with pytest.raises(ValueError, match="Qwen4-Exp"):
            Qwen4ExpForCausalLM(model_cfg)

    for good_kind in ("none", "mtp_vanilla", "mtp_vanilla_tree_flag", "mtp_eagle_linear"):
        Qwen4ExpForCausalLM.validate_spec_config(_make_spec_config(good_kind, tmp_path), cfg)


def test_spec_dec_one_engine_init_enforces_subclass_recurrent_contract(tmp_path) -> None:
    """SpecDecOneEngineForCausalLM enforces the recurrent manager contract declared on subclasses."""

    class _RecurrentOneEngineModel(SpecDecOneEngineForCausalLM):
        @classmethod
        def get_recurrent_state_spec(cls, pretrained_config):
            return RecurrentStateSpec(
                layers=(
                    LayerStateSpec(kind=LayerKind.RECURRENT),
                    LayerStateSpec(kind=LayerKind.ATTENTION),
                )
            )

        @classmethod
        def get_recurrent_kv_cache_manager_cls(cls, pretrained_config):
            return Qwen35HybridCacheManager

    class _PlainOneEngineModel(SpecDecOneEngineForCausalLM):
        pass

    dummy_model = torch.nn.Module()
    for bad_kind in ("pard", "eagle3_tree", "mtp_eagle_tree"):
        model_cfg = _model_config(_text_config("gdn"), _make_spec_config(bad_kind, tmp_path))
        with pytest.raises(ValueError):
            _RecurrentOneEngineModel(dummy_model, model_cfg)

    # Non-recurrent subclass passes the contract hook even for workers that omit recurrent commits.
    plain_wrapper = object.__new__(_PlainOneEngineModel)
    plain_wrapper._validate_one_engine_spec_config(
        _model_config(_llama_config(), _make_spec_config("pard", tmp_path))
    )


@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
@pytest.mark.parametrize("requested_num_spec", [None, 0])
def test_v2_kda_managers_reject_ngram_without_active_replay(
    monkeypatch, tmp_path, manager_cls, requested_num_spec: int | None
) -> None:
    monkeypatch.setitem(
        manager_cls._supported_host_drafter_modes.__globals__,
        "get_kda_replay_num_spec",
        lambda spec, *, manager_supports_replay: None,
    )
    mgr = object.__new__(manager_cls)
    mgr.spec_config = _make_spec_config("ngram", tmp_path)
    mgr._model_config = None
    mgr._requested_num_spec = requested_num_spec
    mgr._requested_draft_records = False
    mgr._kda_replay = None
    mgr._kda_mtp_replay = False
    mgr.kda_context_only = False
    mgr._mamba_ssm_stochastic_rounding = False
    mgr._state_layout = _minimal_state_layout(mgr.spec_config)
    with pytest.raises(ValueError, match="NGRAM"):
        mgr._validate_spec_config()


@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_v2_kda_context_only_manager_allows_ngram_with_active_replay(tmp_path, manager_cls) -> None:
    """Disaggregated context servers with KDA replay configured do not reject NGram."""
    mgr = object.__new__(manager_cls)
    mgr.spec_config = _make_spec_config("ngram", tmp_path)
    mgr._model_config = None
    mgr._requested_num_spec = 2
    mgr._requested_draft_records = False
    mgr._kda_replay = None
    mgr._kda_mtp_replay = False
    mgr.kda_context_only = True
    mgr._mamba_ssm_stochastic_rounding = False
    mgr._state_layout = _minimal_state_layout(mgr.spec_config)
    mgr._validate_spec_config()
    assert mgr._initialize_spec_state() is None


def test_qwen4_exp_manager_follows_gdn_rules_for_non_qwen4_gdn_without_side_state(
    tmp_path,
) -> None:
    """GDN configs without QSA/PLE follow GDN rules rather than Qwen4Exp rules, also when the
    manager is given no pretrained config."""
    gdn_cfg = _text_config("gdn")
    for allowed_kind in ("eagle3_linear", "sa", "dflash", "save_hidden_states"):
        spec_config = _make_spec_config(allowed_kind, tmp_path)
        Qwen4ExpHybridCacheManager.validate_spec_config(
            spec_config, model_config=_model_config(gdn_cfg, spec_config)
        )
        Qwen4ExpHybridCacheManager.validate_spec_config(spec_config)

    for rejected_kind in ("mtp_eagle_tree", "eagle3_tree", "pard", "ngram", "user_provided"):
        spec_config = _make_spec_config(rejected_kind, tmp_path)
        with pytest.raises(ValueError):
            Qwen4ExpHybridCacheManager.validate_spec_config(
                spec_config, model_config=_model_config(gdn_cfg, spec_config)
            )


def test_qwen4_exp_manager_side_state_contract_follows_its_ple_state(tmp_path) -> None:
    """Without a pretrained config, PLE state alone selects the Qwen4-Exp side-state contract."""
    mgr = object.__new__(Qwen4ExpHybridCacheManager)
    mgr._pretrained_config = None
    mgr._qsa_enabled = False
    mgr._model_config = None
    mgr.spec_config = _make_spec_config("sa", tmp_path)

    mgr._ple_params = None
    mgr._validate_spec_config()

    mgr._ple_params = object()
    with pytest.raises(ValueError, match="Qwen4-Exp"):
        mgr._validate_spec_config()


@pytest.mark.parametrize("spec_kind", ["ngram", "user_provided"])
def test_qwen4_exp_manager_leaves_host_drafters_to_the_cache_the_executor_builds(
    tmp_path, spec_kind: str
) -> None:
    """check_host_drafter=False leaves host-drafter modes to the cache the executor builds."""
    spec_config = _make_spec_config(spec_kind, tmp_path)
    model_config = _model_config(_text_config("qwen4"), spec_config)

    Qwen4ExpHybridCacheManager.validate_spec_config(
        spec_config, model_config=model_config, check_host_drafter=False
    )
    with pytest.raises(ValueError, match="Qwen4-Exp"):
        Qwen4ExpHybridCacheManager.validate_spec_config(spec_config, model_config=model_config)
