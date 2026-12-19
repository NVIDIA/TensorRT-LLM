# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The recurrent state a model declares, against the geometry the cache managers use."""

import copy
import math
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
    Glm5NextCacheManager,
    get_glm5_next_cache_params,
)
from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import (
    MODEL_CLASS_MAPPING,
    declares_recurrent_state,
    get_model_config_recurrent_state_spec,
    resolve_model_class,
    resolve_recurrent_kv_cache_manager_cls,
    resolve_recurrent_state_spec,
)
from tensorrt_llm._torch.modules.fla.cache_manager import (
    Qwen35HybridCacheManager,
    get_gdn_cache_params,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KimiK3HybridCacheManager,
    get_kimi_cache_params,
)
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    NemotronHybridCacheManager,
    get_nemotron_cache_params,
)
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
    NemotronShortcutCacheManager,
    get_nemotron_shortcut_cache_params,
)
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
    PLE_CONV_STATE,
    PLE_NGRAM_CONTEXT,
    Qwen4ExpHybridCacheManager,
    _qwen4_exp_ple_state_bytes_per_rank,
)
from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager, get_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.config_utils import (
    extract_mamba_kv_cache_params,
    mamba_effective_tp_size,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaLayerCache,
    MambaRole,
    MambaStateLayout,
    resolve_mamba_base_geometry,
    resolve_mamba_layer_masks,
    resolve_mamba_state_layout,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import (
    ByHead,
    Replicated,
    RoleLayoutV2,
    Sectioned,
)
from tensorrt_llm._torch.pyexecutor.model_loader import _validate_and_adjust_mamba_snapshot_config
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    CacheTypeCpp,
    DataType,
    SpeculativeAcceptance,
    SpeculativeAcceptancePhase,
)
from tensorrt_llm._torch.recurrent_state_spec import (
    LayerKind,
    LayerStateSpec,
    PlaneShard,
    RecurrentStateSpec,
    StatePlaneSpec,
    mamba_params_from_recurrent_state_spec,
    recurrent_state_spec_from_mamba_params,
)
from tensorrt_llm.llmapi.llm_args import (
    BlockReuseConfig,
    CacheTransceiverConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

skip_no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def clear_mamba_manager_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear env vars that override recurrent KV cache manager selection."""
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)


# Family -> (architecture, model_type) of its four-layer text config.
_TEXT_MODELS = {
    "nemotron": ("NemotronHForCausalLM", "nemotron_h"),
    "gdn": ("Qwen3_5MoeForCausalLM", "qwen3_5_moe"),
    "qwen4": ("Qwen4ExpForCausalLM", "qwen4_exp_text"),
    "kimi": ("KimiLinearForCausalLM", "kimi_linear"),
    "glm": ("Glm5NextForCausalLM", "glm5_next_text"),
    "shortcut": (
        NemotronShortcutTextConfig.causal_lm_architecture,
        NemotronShortcutTextConfig.model_type,
    ),
}

# Family -> function of its cache manager module that reads the geometry from a text config.
_FAMILY_CACHE_PARAMS = {
    "nemotron": get_nemotron_cache_params,
    "gdn": get_gdn_cache_params,
    "qwen4": get_gdn_cache_params,
    "kimi": get_kimi_cache_params,
    "glm": get_glm5_next_cache_params,
    "shortcut": get_nemotron_shortcut_cache_params,
}

# Family -> V2 cache manager class that holds its recurrent state.
_FAMILY_MANAGERS = {
    "nemotron": NemotronHybridCacheManager,
    "gdn": Qwen35HybridCacheManager,
    "qwen4": Qwen4ExpHybridCacheManager,
    "kimi": KimiK3HybridCacheManager,
    "glm": Glm5NextCacheManager,
    "shortcut": NemotronShortcutCacheManager,
}

# Every architecture name registered or declared for a text model of a recurrent family.

_TEXT_ARCHITECTURES = [
    ("nemotron", "NemotronHForCausalLM"),
    ("nemotron", "NemotronHPuzzleForCausalLM"),
    ("gdn", "Qwen3NextForCausalLM"),
    ("gdn", "Qwen3_5MoeForCausalLM"),
    ("gdn", "Qwen3_5ForCausalLM"),
    ("qwen4", "Qwen4ExpForCausalLM"),
    ("kimi", "KimiLinearForCausalLM"),
    ("glm", "Glm5NextForCausalLM"),
    ("shortcut", NemotronShortcutTextConfig.causal_lm_architecture),
]

# Wrapper architecture -> (family, architecture of the language model, field that holds its
# config, model_type of the composite config).
_WRAPPERS = {
    "NemotronH_Nano_VL_V2": (
        "nemotron",
        "NemotronHForCausalLM",
        "llm_config",
        "NemotronH_Nano_VL_V2",
    ),
    "NemotronH_Nano_Omni_Reasoning_V3": (
        "nemotron",
        "NemotronHForCausalLM",
        "llm_config",
        "NemotronH_Nano_Omni_Reasoning_V3",
    ),
    "NemotronH_Omni_Reasoning_V3": (
        "nemotron",
        "NemotronHForCausalLM",
        "llm_config",
        "NemotronH_Omni_Reasoning_V3",
    ),
    "Qwen3_5MoeForConditionalGeneration": (
        "gdn",
        "Qwen3_5MoeForCausalLM",
        "text_config",
        "qwen3_5_moe",
    ),
    "Qwen3_5ForConditionalGeneration": ("gdn", "Qwen3_5ForCausalLM", "text_config", "qwen3_5"),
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
    "KimiK3ForConditionalGeneration": ("kimi", "KimiLinearForCausalLM", "text_config", "kimi_k3"),
    "KimiK31ForConditionalGeneration": ("kimi", "KimiLinearForCausalLM", "text_config", "kimi_k31"),
    "Glm5NextForConditionalGeneration": (
        "glm",
        "Glm5NextForCausalLM",
        "text_config",
        "glm5_next",
    ),
}

# (wrapper architecture, whether the composite config mirrors the text fields).
_WRAPPER_CASES = [
    (architecture, mirrored)
    for architecture, (_, _, field, _) in sorted(_WRAPPERS.items())
    for mirrored in ((False, True) if field == "text_config" else (False,))
]

# Family -> (conv dtype, SSM dtype, {ranks sharing a request: (conv shape, conv sections, SSM
# shape)}) of the state buffers the V2 managers allocate for `_text_config(family)`.
_MANAGER_LAYOUT = {
    "nemotron": (
        torch.bfloat16,
        torch.bfloat16,
        {1: ((64, 3), (32, 16, 16), (4, 8, 16)), 2: ((32, 3), (16, 8, 8), (2, 8, 16))},
    ),
    "gdn": (
        torch.bfloat16,
        torch.bfloat16,
        {1: ((48, 3), (8, 8, 32), (4, 8, 8)), 2: ((24, 3), (4, 4, 16), (2, 8, 8))},
    ),
    "qwen4": (
        torch.bfloat16,
        torch.bfloat16,
        {1: ((48, 3), (8, 8, 32), (4, 8, 8)), 2: ((24, 3), (4, 4, 16), (2, 8, 8))},
    ),
    "kimi": (
        torch.bfloat16,
        torch.float32,
        {1: ((96, 3), (32, 32, 32), (4, 8, 8)), 2: ((48, 3), (16, 16, 16), (2, 8, 8))},
    ),
    "glm": (
        torch.bfloat16,
        torch.float32,
        {1: ((96, 3), (32, 32, 32), (4, 8, 8)), 2: ((48, 3), (16, 16, 16), (2, 8, 8))},
    ),
    "shortcut": (
        torch.bfloat16,
        torch.float32,
        {
            1: ((176, 3), (16, 16, 16, 32, 32, 32, 32), (4, 4, 8)),
            2: ((88, 3), (8, 8, 8, 16, 16, 16, 16), (2, 4, 8)),
        },
    ),
}


def _text_config(
    family: str, *, architecture: str | None = None, recurrent: bool = True
) -> SimpleNamespace:
    """A four-layer text config: layers 0 and 2 are recurrent unless ``recurrent`` is False."""
    default_architecture, model_type = _TEXT_MODELS[family]
    config = SimpleNamespace(
        architectures=[architecture or default_architecture],
        model_type=model_type,
        vocab_size=163840,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        dtype=torch.bfloat16,
        torch_dtype=torch.bfloat16,
    )
    if family == "nemotron":
        config.hybrid_override_pattern = "M*M*" if recurrent else "****"
        config.ssm_state_size, config.conv_kernel = 16, 4
        config.mamba_num_heads, config.n_groups, config.mamba_head_dim = 4, 1, 8
    elif family in ("gdn", "qwen4"):
        config.layer_types = (
            ["linear_attention", "full_attention"] * 2 if recurrent else ["full_attention"] * 4
        )
        config.linear_key_head_dim, config.linear_conv_kernel_dim = 8, 4
        config.linear_num_value_heads, config.linear_num_key_heads = 4, 1
        config.linear_value_head_dim = 8
        if family == "qwen4":
            config.ple_layer_ids = [1] if recurrent else []
            config.ple_conv_kernel_size, config.ngram_size, config.hc_count = 2, 3, 1
    elif family == "shortcut":
        config.layer_types = (
            ["linear_attention", "full_attention"] * 2 if recurrent else ["full_attention"] * 4
        )
        config.gdp_num_heads, config.gdp_head_dim, config.gdp_key_head_dim = 4, 4, 8
        config.gdp_conv_kernel, config.gdp_conv_dim = 4, 176
        config.gdp_conv_section_widths = [16] * 3 + [32] * 4
        config.head_dim, config.index_topk, config.index_head_dim = 16, None, 16
    else:
        config.kv_lora_rank, config.qk_rope_head_dim, config.index_head_dim = 32, 8, 16
        config.linear_attn_config = {
            "head_dim": 8,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3] if recurrent else [],
            "full_attn_layers": [2, 4] if recurrent else [1, 2, 3, 4],
        }
        config.layer_types = (
            ["linear_attention", "deepseek_sparse_attention"] * 2
            if recurrent
            else ["deepseek_sparse_attention"] * 4
        )
    return config


def _wrapper_config(architecture: str, *, mirrored: bool) -> SimpleNamespace:
    """The composite config of a VLM wrapper around ``_text_config``.

    ``mirrored`` copies the text fields the composite config lacks onto it, as config loading does
    for a ``text_config``.
    """
    family, text_architecture, field, model_type = _WRAPPERS[architecture]
    text_config = _text_config(family, architecture=text_architecture)
    config = SimpleNamespace(
        architectures=[architecture],
        model_type=model_type,
        dtype=text_config.dtype,
        torch_dtype=text_config.torch_dtype,
        **{field: text_config},
    )
    if mirrored:
        for name, value in vars(text_config).items():
            if not hasattr(config, name):
                setattr(config, name, value)
    return config


def _base_planes(layer: LayerStateSpec) -> tuple[StatePlaneSpec, StatePlaneSpec]:
    planes = {plane.role: plane for plane in layer.planes}
    return planes[MambaRole.CONV_STATE], planes[MambaRole.SSM_STATE]


def _num_bytes(plane: StatePlaneSpec, num_shards: int) -> int:
    return math.prod(plane.local_shape(num_shards)) * plane.dtype.itemsize


def test_plane_splits_only_its_sharded_axis():
    conv = StatePlaneSpec(
        role=MambaRole.CONV_STATE,
        shape=(48, 3),
        dtype=torch.bfloat16,
        shard=PlaneShard(axis=0, sections=(32, 8, 8)),
    )
    assert conv.local_shape(4) == (12, 3)
    assert conv.local_sections(4) == (8, 2, 2)
    with pytest.raises(ValueError, match="cannot split evenly"):
        conv.local_shape(5)

    # Each section is split on its own, so sections that are not multiples of the rank count
    # leave part of the local axis outside every section.
    uneven = StatePlaneSpec(
        role=MambaRole.CONV_STATE,
        shape=(16, 3),
        dtype=torch.bfloat16,
        shard=PlaneShard(axis=0, sections=(5, 5, 6)),
    )
    assert uneven.local_shape(2) == (8, 3)
    assert uneven.local_sections(2) == (2, 2, 3)

    whole = StatePlaneSpec(role=PLE_NGRAM_CONTEXT, shape=(2,), dtype=torch.int64)
    assert whole.local_shape(4) == (2,)
    assert whole.local_sections(4) == ()


@pytest.mark.parametrize(
    "build, message",
    [
        (
            lambda: StatePlaneSpec(
                MambaRole.CONV_STATE, (48, 3), torch.bfloat16, PlaneShard(axis=0, sections=(32, 8))
            ),
            "do not add up",
        ),
        (
            lambda: StatePlaneSpec(
                MambaRole.CONV_STATE, (48, 3), torch.bfloat16, PlaneShard(sections=(48,))
            ),
            "no sharded axis",
        ),
        (
            lambda: StatePlaneSpec(
                MambaRole.CONV_STATE, (48, 3), torch.bfloat16, PlaneShard(axis=2)
            ),
            "outside its shape",
        ),
        (
            lambda: LayerStateSpec(
                LayerKind.ATTENTION, (StatePlaneSpec(MambaRole.SSM_STATE, (4,), torch.bfloat16),)
            ),
            "cannot carry recurrent state",
        ),
        (
            lambda: LayerStateSpec(
                LayerKind.RECURRENT,
                (StatePlaneSpec(MambaRole.SSM_STATE, (4,), torch.bfloat16),) * 2,
            ),
            "more than once",
        ),
        (
            lambda: recurrent_state_spec_from_mamba_params(
                extract_mamba_kv_cache_params(_text_config("nemotron")), conv_sections="b_c_x"
            ),
            "Unsupported convolution section order",
        ),
    ],
)
def test_malformed_declaration_is_rejected(build, message):
    with pytest.raises(ValueError, match=message):
        build()


# Planes of a layer with 4 heads of dimension 8, state size 8 and one group.
_CONV_PLANE = StatePlaneSpec(
    MambaRole.CONV_STATE, (48, 3), torch.bfloat16, PlaneShard(axis=0, sections=(32, 8, 8))
)
_SSM_PLANE = StatePlaneSpec(MambaRole.SSM_STATE, (4, 8, 8), torch.bfloat16, PlaneShard(axis=0))


@pytest.mark.parametrize(
    "layers, message",
    [
        ([(_SSM_PLANE,)], "no convolution or no SSM plane"),
        (
            [(_CONV_PLANE, _SSM_PLANE), (_CONV_PLANE, replace(_SSM_PLANE, dtype=torch.float32))],
            "different convolution or SSM planes",
        ),
        # The convolution width cannot be smaller than the value-head width (32).
        (
            [
                (
                    replace(_CONV_PLANE, shape=(16, 3), shard=PlaneShard(axis=0, sections=(8, 8))),
                    _SSM_PLANE,
                )
            ],
            "cannot express",
        ),
        # The remaining width must represent pairs of groups with state size 8.
        (
            [
                (
                    replace(
                        _CONV_PLANE,
                        shape=(47, 3),
                        shard=PlaneShard(axis=0, sections=(31, 8, 8)),
                    ),
                    _SSM_PLANE,
                )
            ],
            "cannot express",
        ),
        (
            [(replace(_CONV_PLANE, shard=PlaneShard(axis=0, sections=(32, -8, 24))), _SSM_PLANE)],
            "cannot express",
        ),
        # The parameters split the heads across ranks; this plane is whole on every rank.
        ([(_CONV_PLANE, replace(_SSM_PLANE, shard=PlaneShard()))], "cannot express"),
    ],
    ids=[
        "missing_plane",
        "layers_differ",
        "conv_width_below_inner",
        "ungrouped_conv_width",
        "negative_section",
        "ssm_not_sharded",
    ],
)
def test_cache_params_need_one_mamba_style_geometry(layers, message):
    spec = RecurrentStateSpec(
        layers=tuple(LayerStateSpec(LayerKind.RECURRENT, planes) for planes in layers)
    )

    with pytest.raises(ValueError, match=message):
        mamba_params_from_recurrent_state_spec(spec)


def test_shortcut_explicit_convolution_sections_round_trip():
    config = _text_config("shortcut")
    spec = resolve_recurrent_state_spec(config, quant_config=QuantConfig())

    params = mamba_params_from_recurrent_state_spec(spec, num_draft_layers=1)

    assert params.num_draft_layers == 1
    assert (
        recurrent_state_spec_from_mamba_params(
            params, conv_sections=tuple(config.gdp_conv_section_widths)
        )
        == spec
    )


@pytest.mark.parametrize("family, architecture", _TEXT_ARCHITECTURES)
@pytest.mark.parametrize("recurrent", [True, False])
@pytest.mark.parametrize("ssm_cache_dtype", [None, "float32"])
def test_declaration_matches_cache_params_and_state_budget(
    family, architecture, recurrent, ssm_cache_dtype
):
    config = _text_config(family, architecture=architecture, recurrent=recurrent)
    quant_config = QuantConfig(mamba_ssm_cache_dtype=ssm_cache_dtype)
    params = _FAMILY_CACHE_PARAMS[family](config, quant_config=quant_config)

    spec = resolve_recurrent_state_spec(config, quant_config=quant_config)

    assert declares_recurrent_state(config)
    assert list(spec.recurrent_layer_mask) == params.mamba_layer_mask
    assert list(spec.attention_layer_mask) == params.target_full_attention_layer_mask
    assert any(spec.recurrent_layer_mask) == recurrent
    model_config = ModelConfig(pretrained_config=config)
    assert model_config.get_num_mamba_layers() == sum(params.mamba_layer_mask)
    assert model_config.get_num_attention_layers() == sum(params.target_full_attention_layer_mask)
    if recurrent:
        assert extract_mamba_kv_cache_params(config, quant_config=quant_config) == params
    else:
        with pytest.raises(ValueError, match="carries no state geometry"):
            extract_mamba_kv_cache_params(config, quant_config=quant_config)
    for layer in spec.layers:
        if layer.kind is not LayerKind.RECURRENT:
            assert layer.planes == ()
            continue
        conv, ssm = _base_planes(layer)
        assert conv.dtype == params.dtype
        assert ssm.dtype == params.mamba_ssm_cache_dtype
        for mapping in (
            Mapping(),
            Mapping(world_size=2, tp_size=2),
            Mapping(world_size=4, tp_size=4),
            Mapping(world_size=2, tp_size=2, enable_attention_dp=True),
        ):
            num_shards = mamba_effective_tp_size(mapping)
            assert _num_bytes(conv, num_shards) + _num_bytes(
                ssm, num_shards
            ) == params.get_states_bytes_per_layer(mapping)


@pytest.mark.parametrize("family", sorted(_MANAGER_LAYOUT))
@pytest.mark.parametrize("num_shards", [1, 2])
def test_declared_geometry_matches_manager_layout(family, num_shards):
    conv_dtype, ssm_dtype, layouts = _MANAGER_LAYOUT[family]
    conv_shape, conv_sections, ssm_shape = layouts[num_shards]

    spec = resolve_recurrent_state_spec(_text_config(family), quant_config=QuantConfig())

    assert [layer.kind for layer in spec.layers] == [
        LayerKind.RECURRENT,
        LayerKind.ATTENTION,
        LayerKind.RECURRENT,
        LayerKind.ATTENTION,
    ]
    for layer_idx in (0, 2):
        conv, ssm = _base_planes(spec.layers[layer_idx])
        assert (conv.local_shape(num_shards), conv.dtype) == (conv_shape, conv_dtype)
        assert conv.local_sections(num_shards) == conv_sections
        assert (ssm.local_shape(num_shards), ssm.dtype) == (ssm_shape, ssm_dtype)


def test_nemotron_layers_without_cache_are_declared_as_none():
    config = _text_config("nemotron")
    config.hybrid_override_pattern = "M-*E"

    spec = resolve_recurrent_state_spec(config)

    assert [layer.kind for layer in spec.layers] == [
        LayerKind.RECURRENT,
        LayerKind.NONE,
        LayerKind.ATTENTION,
        LayerKind.NONE,
    ]


def test_qwen4_exp_declares_ple_state_on_its_ple_layer():
    config = _text_config("qwen4")
    params = extract_mamba_kv_cache_params(config, quant_config=QuantConfig())

    spec = resolve_recurrent_state_spec(config, quant_config=QuantConfig())

    assert [plane.role for plane in spec.layers[2].planes] == [
        MambaRole.CONV_STATE,
        MambaRole.SSM_STATE,
    ]
    ple = {plane.role: plane for plane in spec.layers[0].planes[2:]}
    assert (ple[PLE_CONV_STATE].shape, ple[PLE_CONV_STATE].dtype) == ((64, 3), torch.bfloat16)
    assert (ple[PLE_NGRAM_CONTEXT].shape, ple[PLE_NGRAM_CONTEXT].dtype) == ((2,), torch.int64)
    assert all(plane.local_shape(2) == plane.shape for plane in ple.values())
    assert sum(_num_bytes(plane, 1) for plane in ple.values()) == (
        _qwen4_exp_ple_state_bytes_per_rank(
            SimpleNamespace(pretrained_config=config),
            params,
            Mapping(),
            spec_config=None,
            use_separate_draft_kv_cache=False,
        )
    )


@pytest.mark.parametrize("architecture, mirrored", _WRAPPER_CASES)
def test_wrapper_declares_the_state_of_its_language_model(
    clear_mamba_manager_env: None, architecture: str, mirrored: bool
) -> None:
    config = _wrapper_config(architecture, mirrored=mirrored)
    text_config = getattr(config, _WRAPPERS[architecture][2])

    spec = resolve_recurrent_state_spec(config, quant_config=QuantConfig())

    assert spec is not None
    assert declares_recurrent_state(config)
    assert spec == resolve_recurrent_state_spec(text_config, quant_config=QuantConfig())
    model_config = ModelConfig(pretrained_config=config)
    assert model_config.get_num_mamba_layers() == 2
    family = _WRAPPERS[architecture][0]
    assert resolve_recurrent_kv_cache_manager_cls(config) is _FAMILY_MANAGERS[family]
    assert (
        get_kv_cache_manager_cls(
            model_config, KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False)
        )
        is _FAMILY_MANAGERS[family]
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "NemotronH_Nano_VL_V2",
        "NemotronH_Nano_Omni_Reasoning_V3",
        "NemotronH_Omni_Reasoning_V3",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "MiniCPMV4_6ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ],
)
def test_snapshot_config_validation_covers_vlm_composite_configs(architecture: str) -> None:
    """Composite VLM wrappers with recurrent text backbones enforce snapshot-reuse rules."""
    model_config = ModelConfig(pretrained_config=_wrapper_config(architecture, mirrored=False))
    no_policy = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(enable_block_reuse=True, use_kv_cache_manager_v2=True),
    )
    _validate_and_adjust_mamba_snapshot_config(model_config, no_policy)
    assert no_policy.kv_cache_config.enable_block_reuse is False


def test_vlm_branch_snapshot_preserves_block_reuse_and_minicpm_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLM snapshot policies preserve reuse, and MiniCPM-V 4.6 avoids default rebuilds."""
    from collections import defaultdict

    from tensorrt_llm._torch.pyexecutor import model_loader as model_loader_mod
    from tensorrt_llm._torch.virtual_memory import RestoreMode
    from tensorrt_llm.llmapi import llm_args as llm_args_mod
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, MambaStateConfig, SleepConfig

    qwen35_vl = ModelConfig(
        pretrained_config=_wrapper_config("Qwen3_5ForConditionalGeneration", mirrored=False)
    )
    branch_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=True,
            block_reuse_config=BlockReuseConfig(enable_branch_snapshot=True),
            use_kv_cache_manager_v2=True,
        ),
    )
    _validate_and_adjust_mamba_snapshot_config(qwen35_vl, branch_args)
    assert branch_args.kv_cache_config.enable_block_reuse is True

    minicpm_vl = ModelConfig(
        pretrained_config=_wrapper_config("MiniCPMV4_6ForConditionalGeneration", mirrored=False)
    )
    checkpoint_loader = SimpleNamespace(load_config=lambda *args, **kwargs: minicpm_vl)
    warnings_seen: list[str] = []
    monkeypatch.setattr(
        model_loader_mod.logger,
        "warning",
        lambda msg, *args: warnings_seen.append(msg % args if args else msg),
    )
    monkeypatch.setattr(llm_args_mod, "prefer_pinned", lambda: True)

    def _reuse_warnings() -> list[str]:
        return [
            msg
            for msg in warnings_seen
            if any(term in msg.lower() for term in ("block reuse", "snapshot", "rewind"))
        ]

    sleep_config = SleepConfig(
        restore_modes=defaultdict(
            lambda: RestoreMode.CPU,
            {ExecutorMemoryType.KV_CACHE: RestoreMode.NONE},
        )
    )
    default_kv = KvCacheConfig()
    default_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=default_kv,
        sleep_config=sleep_config,
    )
    model_loader_mod.ModelLoader.load_config_and_apply_defaults(
        "/tmp/dummy_model", default_args, checkpoint_loader
    )
    assert default_args.kv_cache_config.enable_block_reuse is False
    assert default_kv.enable_block_reuse is True
    assert _reuse_warnings() == []
    assert default_args.sleep_config is not None
    assert default_args.sleep_config.restore_modes[ExecutorMemoryType.KV_CACHE] == RestoreMode.NONE
    assert (
        default_args.sleep_config.restore_modes[ExecutorMemoryType.MODEL_WEIGHTS_MAIN]
        == RestoreMode.CPU
    )

    warnings_seen.clear()
    original_block_reuse = BlockReuseConfig(policy="all_reusable", swa_endpoint_rewind_tokens=32)
    original_kv = KvCacheConfig(
        block_reuse_config=original_block_reuse,
        use_kv_cache_manager_v2=True,
    )
    rewind_args = TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=original_kv)
    model_loader_mod.ModelLoader.load_config_and_apply_defaults(
        "/tmp/dummy_model", rewind_args, checkpoint_loader
    )
    assert rewind_args.kv_cache_config.enable_block_reuse is False
    assert rewind_args.kv_cache_config.block_reuse_config.swa_endpoint_rewind_tokens == 0
    assert rewind_args.kv_cache_config is not original_kv
    assert rewind_args.kv_cache_config.block_reuse_config is not original_block_reuse
    assert original_kv.enable_block_reuse is True
    assert original_block_reuse.swa_endpoint_rewind_tokens == 32
    assert any("swa_endpoint_rewind_tokens=32" in msg for msg in warnings_seen)

    for kv_cfg in (
        KvCacheConfig(
            block_reuse_config=BlockReuseConfig(enable_branch_snapshot=True),
            use_kv_cache_manager_v2=True,
        ),
        KvCacheConfig(
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=64),
            use_kv_cache_manager_v2=True,
        ),
        KvCacheConfig(
            mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
            use_kv_cache_manager_v2=True,
        ),
    ):
        warnings_seen.clear()
        policy_args = TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=kv_cfg)
        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", policy_args, checkpoint_loader
        )
        assert policy_args.kv_cache_config.enable_block_reuse is True
        assert _reuse_warnings() == []


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(architectures=["LlamaForCausalLM"], model_type="llama"),
        SimpleNamespace(architectures=["NoSuchArchitectureForCausalLM"]),
        SimpleNamespace(architectures=None, hybrid_override_pattern="M*M*"),
        SimpleNamespace(),
    ],
    ids=["no_recurrent_state", "unregistered", "architectures_none", "no_architectures"],
)
def test_no_declaration_without_a_recurrent_model_class(config):
    assert resolve_recurrent_state_spec(config) is None
    assert resolve_recurrent_kv_cache_manager_cls(config) is None


class _ManagerOnlyModel:
    """A model class that names a recurrent cache manager and declares no recurrent state."""

    @staticmethod
    def get_recurrent_kv_cache_manager_cls(pretrained_config: object) -> type:
        return NemotronHybridCacheManager


class _SpecOnlyModel:
    """A model class that declares recurrent state and names no recurrent cache manager."""

    @staticmethod
    def get_recurrent_state_spec(
        pretrained_config: object, *, quant_config: object = None
    ) -> RecurrentStateSpec:
        return RecurrentStateSpec(layers=(LayerStateSpec(kind=LayerKind.RECURRENT),))


@pytest.mark.parametrize(
    "architectures, params_message",
    [
        (None, "No model class is registered"),
        (["NoSuchArchitectureForCausalLM"], "No model class is registered"),
        (["LlamaForCausalLM"], "not a supported hybrid"),
        (["ManagerOnlyForCausalLM"], "not a supported hybrid"),
    ],
    ids=["architectures_none", "unregistered", "no_declaration", "manager_only"],
)
def test_hybrid_config_without_a_declaring_model_class_is_rejected(
    monkeypatch, architectures, params_message
):
    monkeypatch.setitem(MODEL_CLASS_MAPPING, "ManagerOnlyForCausalLM", _ManagerOnlyModel)
    config = _text_config("nemotron")
    config.architectures = architectures

    with pytest.raises(ValueError, match=params_message):
        extract_mamba_kv_cache_params(config)


@pytest.mark.parametrize(
    "architectures",
    [None, ["NoSuchArchitectureForCausalLM"], ["LlamaForCausalLM"]],
    ids=["architectures_none", "unregistered", "non_recurrent"],
)
def test_kv_cache_manager_selection_treats_undeclared_config_as_non_hybrid(
    architectures: list[str] | None,
) -> None:
    """Without a recurrent declaration on the model class, selection takes the non-hybrid route."""
    config = _text_config("nemotron")
    config.architectures = architectures
    model_config = SimpleNamespace(
        pretrained_config=config,
        sparse_attention_config=None,
        get_num_mamba_layers=lambda: 0,
    )

    assert get_kv_cache_manager_cls(model_config, KvCacheConfig(use_kv_cache_manager_v2=True)) is (
        KVCacheManagerV2
    )


class _TargetWithSpecAndManager(_SpecOnlyModel, _ManagerOnlyModel):
    """A modeling_v2 target declaring both recurrent state and its V2 cache manager."""


def test_modeling_v2_target_recurrent_manager_declaration(
    clear_mamba_manager_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A modeling_v2_target's manager declaration wins and enforces V2-only selection."""
    llama_config = SimpleNamespace(architectures=["LlamaForCausalLM"], model_type="llama")
    model_config = SimpleNamespace(
        pretrained_config=llama_config,
        modeling_v2_target=_TargetWithSpecAndManager,
        sparse_attention_config=None,
        mapping=None,
        spec_config=None,
        get_num_mamba_layers=lambda: 1,
    )

    assert resolve_recurrent_kv_cache_manager_cls(model_config) is NemotronHybridCacheManager
    assert (
        get_kv_cache_manager_cls(model_config, KvCacheConfig(use_kv_cache_manager_v2=True))
        is NemotronHybridCacheManager
    )
    with pytest.raises(ValueError, match="_TargetWithSpecAndManager requires KV cache manager V2"):
        get_kv_cache_manager_cls(model_config, KvCacheConfig(use_kv_cache_manager_v2=False))
    monkeypatch.setenv("TRTLLM_USE_PY_MAMBA", "1")
    with pytest.raises(
        ValueError, match="_TargetWithSpecAndManager supports only KV cache manager V2"
    ):
        get_kv_cache_manager_cls(model_config, KvCacheConfig(use_kv_cache_manager_v2=True))


def test_modeling_v2_target_auto_resolves_kv_cache_manager_v2(
    clear_mamba_manager_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto V2 resolution agrees with V2-only selection for a target-declared recurrent manager."""
    from tensorrt_llm._torch.pyexecutor import model_loader as model_loader_mod

    arch = "TargetOnlyRecurrentForCausalLM"
    pretrained = SimpleNamespace(architectures=[arch], hybrid_override_pattern=None)
    loaded_config = SimpleNamespace(
        pretrained_config=pretrained,
        quant_config=QuantConfig(),
        modeling_v2_target=_TargetWithSpecAndManager,
        sparse_attention_config=None,
        mapping=None,
        spec_config=None,
        get_num_mamba_layers=lambda: 1,
    )
    checkpoint_loader = SimpleNamespace(load_config=lambda *args, **kwargs: loaded_config)
    monkeypatch.setattr(
        model_loader_mod.AutoModelForCausalLM, "_resolve_class", staticmethod(lambda config: None)
    )
    monkeypatch.setattr(model_loader_mod, "get_registered_model_class", lambda name: None)
    monkeypatch.setattr(
        model_loader_mod, "modeling_v2_resolve", lambda config, llm_args: _TargetWithSpecAndManager
    )

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto", enable_block_reuse=False),
    )
    model_loader_mod.ModelLoader.load_config_and_apply_defaults(
        "/tmp/dummy_model", args, checkpoint_loader
    )
    assert args.kv_cache_config.use_kv_cache_manager_v2 is True
    assert (
        get_kv_cache_manager_cls(loaded_config, args.kv_cache_config) is NemotronHybridCacheManager
    )


def test_kv_cache_manager_selection_rejects_half_declared_recurrent_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declaring only a recurrent manager or only a recurrent state spec fails at selection."""
    from tensorrt_llm._torch.modeling_v2 import _router_index

    monkeypatch.setitem(MODEL_CLASS_MAPPING, "ManagerOnlyForCausalLM", _ManagerOnlyModel)
    monkeypatch.setitem(MODEL_CLASS_MAPPING, "SpecOnlyForCausalLM", _SpecOnlyModel)

    manager_only_config = _text_config("nemotron")
    manager_only_config.architectures = ["ManagerOnlyForCausalLM"]
    with pytest.raises(
        ValueError,
        match=(
            "NemotronHybridCacheManager is declared by _ManagerOnlyModel .* "
            "_ManagerOnlyModel declares no recurrent state"
        ),
    ):
        get_kv_cache_manager_cls(
            SimpleNamespace(
                pretrained_config=manager_only_config,
                sparse_attention_config=None,
                get_num_mamba_layers=lambda: 0,
            ),
            KvCacheConfig(),
        )

    target_manager_only_config = _text_config("nemotron")
    target_manager_only_config.architectures = ["LlamaForCausalLM"]
    with pytest.raises(
        ValueError,
        match=(
            "NemotronHybridCacheManager is declared by _ManagerOnlyModel .* "
            "_ManagerOnlyModel declares no recurrent state"
        ),
    ):
        get_kv_cache_manager_cls(
            SimpleNamespace(
                pretrained_config=target_manager_only_config,
                sparse_attention_config=None,
                modeling_v2_target=_ManagerOnlyModel,
                get_num_mamba_layers=lambda: 0,
            ),
            KvCacheConfig(),
        )

    spec_only_config = _text_config("nemotron")
    spec_only_config.architectures = ["SpecOnlyForCausalLM"]
    with pytest.raises(
        ValueError,
        match="_SpecOnlyModel declares recurrent state .* declares no recurrent cache manager",
    ):
        get_kv_cache_manager_cls(
            SimpleNamespace(
                pretrained_config=spec_only_config,
                sparse_attention_config=None,
                get_num_mamba_layers=lambda: 1,
            ),
            KvCacheConfig(),
        )

    # A modeling_v2_target declaring only recurrent state is blamed directly, even when the
    # underlying architecture resolves to a registered non-recurrent class.
    for arch in ("LlamaForCausalLM", "UnregisteredTargetSpecOnlyForCausalLM"):
        target_spec_only_config = _text_config("nemotron")
        target_spec_only_config.architectures = [arch]
        with pytest.raises(
            ValueError,
            match="_SpecOnlyModel declares recurrent state .* declares no recurrent cache manager",
        ):
            get_kv_cache_manager_cls(
                SimpleNamespace(
                    pretrained_config=target_spec_only_config,
                    sparse_attention_config=None,
                    modeling_v2_target=_SpecOnlyModel,
                    get_num_mamba_layers=lambda: 1,
                ),
                KvCacheConfig(),
            )

    monkeypatch.setitem(
        _router_index._RECURRENT_STATE_SPECS,
        "RoutedSpecOnlyForCausalLM",
        _SpecOnlyModel.get_recurrent_state_spec,
    )
    routed_spec_only_config = _text_config("nemotron")
    routed_spec_only_config.architectures = ["RoutedSpecOnlyForCausalLM"]
    with pytest.raises(
        ValueError,
        match="Recurrent state is declared .* @recurrent_kv_cache_managers beside @recurrent_state_specs",
    ):
        get_kv_cache_manager_cls(
            SimpleNamespace(
                pretrained_config=routed_spec_only_config,
                sparse_attention_config=None,
                get_num_mamba_layers=lambda: 1,
            ),
            KvCacheConfig(),
        )


@pytest.mark.parametrize("family, architecture", _TEXT_ARCHITECTURES)
def test_v2_selection_returns_the_cache_manager_the_model_class_declares(
    clear_mamba_manager_env: None, family: str, architecture: str
) -> None:
    config = _text_config(family, architecture=architecture)

    manager_cls = resolve_recurrent_kv_cache_manager_cls(config)

    assert manager_cls is _FAMILY_MANAGERS[family]
    assert (
        get_kv_cache_manager_cls(
            ModelConfig(pretrained_config=config),
            KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
        )
        is manager_cls
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("family", ["kimi", "glm"], ids=["fp4_mla", "v2_only"])
def test_recurrent_manager_can_reject_python_nixl(
    clear_mamba_manager_env: None, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    def reject_transfer(backend: str | None, runtime: str | None) -> None:
        raise ValueError(f"Cannot transfer recurrent state over {backend}/{runtime}")

    config = ModelConfig(
        pretrained_config=_text_config(family),
        attn_backend="TRTLLM",
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4 if family == "kimi" else None),
    )
    monkeypatch.setattr(
        _FAMILY_MANAGERS[family],
        "validate_recurrent_transfer",
        staticmethod(reject_transfer),
        raising=False,
    )
    with pytest.raises(ValueError, match="Cannot transfer recurrent state over NIXL/PYTHON"):
        get_kv_cache_manager_cls(
            config,
            _kv_cache_config(),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_v2", [True, False], ids=["v2", "v1"])
def test_kimi_wrapper_rejects_cpp_state_transfer(
    clear_mamba_manager_env: None, use_v2: bool
) -> None:
    wrapper = _wrapper_config("KimiK3ForConditionalGeneration", mirrored=True)
    del wrapper.model_type
    config = ModelConfig(pretrained_config=wrapper)
    with pytest.raises(ValueError, match="Kimi K3 disaggregated serving requires"):
        get_kv_cache_manager_cls(
            config,
            KvCacheConfig(use_kv_cache_manager_v2=use_v2, enable_block_reuse=False),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="CPP"
            ),
        )


def _kv_cache_config() -> KvCacheConfig:
    return KvCacheConfig(
        use_kv_cache_manager_v2=True, enable_block_reuse=False, max_tokens=256, tokens_per_block=64
    )


def _create_manager(model_config: ModelConfig, manager_cls: type):
    """Build ``manager_cls`` for ``model_config`` through the executor's construction."""
    kv_cache_config = _kv_cache_config()
    return _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=manager_cls,
        mapping=model_config.mapping,
        kv_cache_config=kv_cache_config,
        tokens_per_block=kv_cache_config.tokens_per_block,
        max_seq_len=2048,
        max_batch_size=4,
        spec_config=model_config.spec_config,
        sparse_attention_config=model_config.sparse_attention_config,
        max_num_tokens=256,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )


def test_construction_rejects_a_model_without_a_recurrent_layer():
    """The class selection gives such a model a manager that holds no recurrent state."""
    model_config = ModelConfig(
        pretrained_config=_text_config("nemotron", recurrent=False), quant_config=QuantConfig()
    )

    with pytest.raises(ValueError, match="without a recurrent layer is not supported"):
        _create_manager(model_config, KVCacheManagerV2)


def test_construction_rejects_a_manager_class_that_holds_no_recurrent_state():
    model_config = ModelConfig(
        pretrained_config=_text_config("nemotron"), quant_config=QuantConfig()
    )

    with pytest.raises(ValueError, match="KVCacheManagerV2 holds no recurrent state"):
        _create_manager(model_config, KVCacheManagerV2)


def _expected_role_layout_from_state_plane(plane: StatePlaneSpec, num_shards: int) -> RoleLayoutV2:
    """Derive the expected ``RoleLayoutV2`` of a declared ``StatePlaneSpec`` on one rank."""
    axis = plane.shard.axis
    if axis is None:
        return Replicated()
    if axis != 0:
        raise ValueError(
            f"Plane {plane.role!r} shards on axis {axis}; only axis 0 maps to a RoleLayoutV2"
        )
    local_shape = plane.local_shape(num_shards)
    trailing_bytes = math.prod(local_shape[1:]) * plane.dtype.itemsize
    if plane.shard.sections:
        if any(section % num_shards != 0 for section in plane.shard.sections):
            raise ValueError(
                f"Sections {plane.shard.sections} of plane {plane.role!r} are not evenly "
                f"divisible by {num_shards} shards"
            )
        return Sectioned(
            tuple(section * trailing_bytes for section in plane.local_sections(num_shards)),
            dtype=plane.dtype,
        )
    return ByHead(head_bytes=trailing_bytes, dtype=plane.dtype)


@skip_no_cuda
@pytest.mark.parametrize("family", sorted(_TEXT_MODELS))
@pytest.mark.parametrize(
    "mapping_kwargs", [{}, {"world_size": 2, "tp_size": 2}], ids=["tp1", "tp2"]
)
def test_manager_state_buffers_match_declaration(
    clear_mamba_manager_env: None, family: str, mapping_kwargs: dict[str, int]
) -> None:
    config = _text_config(family)
    mapping = Mapping(**mapping_kwargs)
    model_config = ModelConfig(
        pretrained_config=config, mapping=mapping, quant_config=QuantConfig()
    )
    spec = resolve_recurrent_state_spec(config, quant_config=model_config.quant_config)
    assert spec is not None
    num_shards = mamba_effective_tp_size(mapping)

    manager = _create_manager(
        model_config, get_kv_cache_manager_cls(model_config, _kv_cache_config())
    )
    try:
        assert isinstance(manager, MambaHybridCacheManagerV2)
        recurrent_layers = [
            layer_idx
            for layer_idx, is_recurrent in enumerate(spec.recurrent_layer_mask)
            if is_recurrent
        ]
        assert len(manager.all_conv_states) == len(manager.all_ssm_states) == len(recurrent_layers)
        for layer_idx, conv_state, ssm_state in zip(
            recurrent_layers, manager.all_conv_states, manager.all_ssm_states, strict=True
        ):
            conv, ssm = _base_planes(spec.layers[layer_idx])
            assert (tuple(conv_state.shape[1:]), conv_state.dtype) == (
                conv.local_shape(num_shards),
                conv.dtype,
            )
            assert (tuple(ssm_state.shape[1:]), ssm_state.dtype) == (
                ssm.local_shape(num_shards),
                ssm.dtype,
            )
            assert tuple(manager.conv_section_dims) == conv.local_sections(num_shards)
        page_spec = manager.page_table_spec()
        checked_planes = set()
        for layer_idx in recurrent_layers:
            for plane in spec.layers[layer_idx].planes:
                key = (plane.role, plane)
                if key in checked_planes:
                    continue
                checked_planes.add(key)
                assert page_spec.layout_of(
                    str(plane.role)
                ) == _expected_role_layout_from_state_plane(plane, num_shards)
        if family == "qwen4":
            assert isinstance(manager, Qwen4ExpHybridCacheManager)
            ple = {plane.role: plane for plane in spec.layers[0].planes[2:]}
            ple_conv_state, ple_ngram_context = manager.ple_layer_cache(0)
            assert (tuple(ple_conv_state.shape[1:]), ple_conv_state.dtype) == (
                ple[PLE_CONV_STATE].local_shape(num_shards),
                ple[PLE_CONV_STATE].dtype,
            )
            assert (tuple(ple_ngram_context.shape[1:]), ple_ngram_context.dtype) == (
                ple[PLE_NGRAM_CONTEXT].local_shape(num_shards),
                ple[PLE_NGRAM_CONTEXT].dtype,
            )
    finally:
        manager.shutdown()


class _ToyState:
    """Store the accepted draft position in the first element of each request's state."""

    intermediate_indices = intermediate_ssm = intermediate_conv = None

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        self.layout = context
        self.positions = ssm_states[0][:, 0, 0, 0]

    def reset_slots(self, slots: torch.Tensor, host_slots: list[int]) -> None:
        self.positions[slots] = -1

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> MambaLayerCache:
        return MambaLayerCache(conv=conv, temporal=temporal)

    def update(self, batch: MambaAcceptanceBatch) -> None:
        self.positions[batch.destination_state_indices] = batch.accepted_positions.float()

    def shutdown(self) -> None:
        del self.positions


class _ToyManager(MambaHybridCacheManagerV2):
    auxiliary: SpeculativeAcceptance | None = None

    def _initialize_spec_state(self) -> _ToyState:
        return _ToyState()

    def _commit_auxiliary_speculative_state(self, acceptance: SpeculativeAcceptance) -> None:
        self.auxiliary = acceptance


class _ToyModel:
    @staticmethod
    def get_recurrent_state_spec(
        pretrained_config: object, *, quant_config: object = None
    ) -> RecurrentStateSpec:
        conv = StatePlaneSpec(
            MambaRole.CONV_STATE, (64, 3), torch.bfloat16, PlaneShard(0, (32, 16, 16))
        )
        ssm = StatePlaneSpec(MambaRole.SSM_STATE, (4, 8, 8), torch.float32, PlaneShard(0))
        return RecurrentStateSpec(
            (LayerStateSpec(LayerKind.RECURRENT, (conv, ssm)), LayerStateSpec(LayerKind.ATTENTION))
        )

    @staticmethod
    def get_recurrent_kv_cache_manager_cls(pretrained_config: object) -> type:
        return _ToyManager

    @staticmethod
    def requires_kv_cache_manager_v2(pretrained_config: object) -> bool:
        return True


@skip_no_cuda
def test_toy_recurrent_family_end_to_end(
    clear_mamba_manager_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new family needs only a model declaration, a manager and its state."""
    monkeypatch.setitem(MODEL_CLASS_MAPPING, "ToyForCausalLM", _ToyModel)
    config = ModelConfig(
        pretrained_config=SimpleNamespace(
            architectures=["ToyForCausalLM"],
            model_type="toy",
            vocab_size=128,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_hidden_layers=2,
            dtype=torch.bfloat16,
        ),
        mapping=Mapping(),
        quant_config=QuantConfig(),
        spec_config=MTPDecodingConfig(max_draft_len=2),
    )
    kv = _kv_cache_config()
    manager_cls = get_kv_cache_manager_cls(config, kv)
    assert manager_cls is _ToyManager
    with pytest.raises(ValueError, match="requires KV cache manager V2"):
        get_kv_cache_manager_cls(config, KvCacheConfig(use_kv_cache_manager_v2=False))

    spec = config.get_recurrent_state_spec()
    assert spec is not None
    conv, ssm = _base_planes(spec.layers[0])
    with ExitStack() as cleanup:
        manager = _create_manager(config, manager_cls)
        cleanup.callback(manager.shutdown)
        assert isinstance(manager, _ToyManager)
        state = manager._speculative_state
        assert isinstance(state, _ToyState)
        layer = manager.mamba_layer_cache(0)
        assert layer.conv.shape[1:] == state.layout.conv_state_shape == conv.local_shape(1)
        assert layer.temporal.shape[1:] == state.layout.ssm_state_shape == ssm.local_shape(1)
        assert manager.ssm_bytes == _num_bytes(ssm, 1)
        assert manager.conv_bytes == _num_bytes(conv, 1)
        page_spec = manager.page_table_spec()
        for plane in (conv, ssm):
            assert page_spec.layout_of(str(plane.role)) == _expected_role_layout_from_state_plane(
                plane, 1
            )

        requests = manager.add_dummy_requests([10, 20])
        assert requests
        for request in requests:
            cleanup.callback(manager.free_resources, request)
        manager.prepare_expect_snapshot_points(requests)
        slots = manager.get_state_indices([10, 20])
        assert state.positions[slots].tolist() == [-1, -1]

        # Reverse the batch so acceptance must use the slots from the forward's metadata.
        metadata = AttentionMetadata(
            max_num_requests=4,
            max_num_tokens=8,
            kv_cache_manager=manager,
            request_ids=[20, 10],
            seq_lens=torch.tensor([3, 3], dtype=torch.int32),
            num_contexts=0,
        )
        metadata.prepare()
        assert isinstance(metadata.mamba_metadata, Mamba2Metadata)
        assert metadata.mamba_metadata.state_indices[:2].tolist() == slots[::-1]
        accepted = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
        event = SpeculativeAcceptance(metadata, accepted, num_contexts=0, num_gens=2)
        manager.on_speculative_acceptance(event, SpeculativeAcceptancePhase.BASE_STATE)
        assert layer.temporal[slots, 0, 0, 0].tolist() == [2, 1]
        assert manager.auxiliary is None
        manager.on_speculative_acceptance(event, SpeculativeAcceptancePhase.AUXILIARY_STATE)
        assert manager.auxiliary is event


@pytest.mark.cpu_only
def test_model_config_caches_recurrent_state_spec_and_invalidates_on_mutation(monkeypatch):
    import tensorrt_llm._torch.models.modeling_utils as modeling_utils_mod

    original_resolve = modeling_utils_mod.resolve_recurrent_state_spec
    calls = 0

    def counting_resolve(pretrained_config, *, quant_config=None):
        nonlocal calls
        calls += 1
        return original_resolve(pretrained_config, quant_config=quant_config)

    monkeypatch.setattr(modeling_utils_mod, "resolve_recurrent_state_spec", counting_resolve)

    config = _text_config("nemotron")
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())

    spec_first = model_config.get_recurrent_state_spec()
    assert calls == 1
    assert model_config.get_recurrent_state_spec() is spec_first
    assert model_config.declares_recurrent_state() is True
    assert declares_recurrent_state(model_config) is True
    assert get_model_config_recurrent_state_spec(model_config) is spec_first
    assert model_config.get_num_mamba_layers() == 2
    assert model_config.get_num_attention_layers() == 2
    assert extract_mamba_kv_cache_params(model_config).num_mamba_layers == 2
    assert calls == 1

    # Explicit quant_config override returns the overridden dtype without disturbing the cache.
    override_spec = get_model_config_recurrent_state_spec(
        model_config, quant_config=QuantConfig(mamba_ssm_cache_dtype="float32")
    )
    assert calls == 2
    assert override_spec is not None and override_spec is not spec_first
    assert _base_planes(override_spec.layers[0])[1].dtype == torch.float32
    assert model_config.get_recurrent_state_spec() is spec_first
    assert calls == 2

    # In-place quant_config.mamba_ssm_cache_dtype mutation invalidates the cache.
    model_config.quant_config.mamba_ssm_cache_dtype = "float32"
    spec_fp32 = model_config.get_recurrent_state_spec()
    assert calls == 3
    assert spec_fp32 is not None and spec_fp32 is not spec_first
    _, ssm_fp32 = _base_planes(spec_fp32.layers[0])
    assert ssm_fp32.dtype == torch.float32

    # In-place geometry-only mutation (ssm_state_size) invalidates the cache.
    config.ssm_state_size = 32
    spec_wider_ssm = model_config.get_recurrent_state_spec()
    assert calls == 4
    assert spec_wider_ssm is not None
    assert _base_planes(spec_wider_ssm.layers[0])[1].shape[2] == 32

    # Reassigning pretrained_config (e.g., VLM wrapper post_config) invalidates the cache.
    new_config = _text_config("gdn")
    model_config.pretrained_config = new_config
    spec_gdn = model_config.get_recurrent_state_spec()
    assert calls == 5
    assert spec_gdn is not None and spec_gdn is not spec_wider_ssm

    # In-place full_attention_interval mutation without layer_types invalidates the cache.
    new_config.layer_types = None
    new_config.full_attention_interval = 2
    assert model_config.get_num_attention_layers() == 2
    assert calls == 6
    new_config.full_attention_interval = 4
    assert model_config.get_num_attention_layers() == 1
    assert calls == 7

    # In-place num_hidden_layers mutation alone invalidates the cache.
    new_config.num_hidden_layers = 8
    assert len(model_config.get_recurrent_state_spec().layers) == 8
    assert calls == 8

    # copy.copy / copy_with / dataclasses.replace do not leak stale cached specs.
    spec_before_copy = model_config.get_recurrent_state_spec()
    assert calls == 8
    copied = copy.copy(model_config)
    copied.pretrained_config = _text_config("kimi")
    spec_kimi = copied.get_recurrent_state_spec()
    assert calls == 9
    assert spec_kimi is not None
    _, ssm_kimi = _base_planes(spec_kimi.layers[0])
    assert ssm_kimi.dtype == torch.float32
    assert model_config.get_recurrent_state_spec() is spec_before_copy
    assert calls == 9

    # Changing architectures invalidates the cache (e.g., switching to a non-recurrent model).
    new_config.architectures = ["LlamaForCausalLM"]
    assert model_config.get_recurrent_state_spec() is None
    assert model_config.declares_recurrent_state() is False
    assert calls == 10


@pytest.mark.cpu_only
def test_model_config_caches_none_spec_for_non_recurrent_model(monkeypatch):
    import tensorrt_llm._torch.models.modeling_utils as modeling_utils_mod

    original_resolve = modeling_utils_mod.resolve_recurrent_state_spec
    calls = 0

    def counting_resolve(pretrained_config, *, quant_config=None):
        nonlocal calls
        calls += 1
        return original_resolve(pretrained_config, quant_config=quant_config)

    monkeypatch.setattr(modeling_utils_mod, "resolve_recurrent_state_spec", counting_resolve)

    config = SimpleNamespace(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        num_hidden_layers=4,
        torch_dtype=torch.bfloat16,
    )
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    assert model_config.get_recurrent_state_spec() is None
    assert model_config.declares_recurrent_state() is False
    assert model_config.get_num_mamba_layers() == 0
    assert model_config.get_num_attention_layers() == 4
    assert calls == 1


@pytest.mark.cpu_only
def test_model_config_invalidates_cached_none_after_register_auto_model(monkeypatch):
    import tensorrt_llm._torch.models.modeling_utils as modeling_utils_mod

    arch = "LateRegisteredRecurrentForCausalLM"
    assert arch not in MODEL_CLASS_MAPPING

    config = _text_config("nemotron", architecture=arch)
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    assert model_config.get_recurrent_state_spec() is None
    assert model_config.get_num_mamba_layers() == 0

    nemotron_cls = modeling_utils_mod.get_registered_model_class("NemotronHForCausalLM")
    assert nemotron_cls is not None

    monkeypatch.setitem(MODEL_CLASS_MAPPING, arch, nemotron_cls)
    spec = model_config.get_recurrent_state_spec()
    assert spec is not None
    assert model_config.get_num_mamba_layers() == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("wrapper", "modeling_v2"),
    [(False, True), (True, True), (True, False)],
    ids=["modeling-v2", "minicpm-modeling-v2", "minicpm-built-in"],
)
def test_recurrent_spec_cache_refreshes_after_provider_registration(
    monkeypatch, wrapper, modeling_v2
):
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM

    architecture = "LateRegisteredRecurrentStateProvider"
    text_config = _text_config("nemotron", architecture=architecture)
    config = text_config
    if wrapper:
        config = _wrapper_config("MiniCPMV4_6ForConditionalGeneration", mirrored=False)
        config.text_config = text_config
    quant_config = QuantConfig()
    model_config = ModelConfig(pretrained_config=config, quant_config=quant_config)
    assert model_config.get_recurrent_state_spec() is None
    assert model_config.get_num_mamba_layers() == 0

    if modeling_v2:
        monkeypatch.setattr(
            _router_index, "_RECURRENT_STATE_SPECS", _router_index._RECURRENT_STATE_SPECS.copy()
        )
        _router_index.recurrent_state_specs(architecture)(
            NemotronHForCausalLM.get_recurrent_state_spec
        )
    else:
        monkeypatch.setitem(MODEL_CLASS_MAPPING, architecture, NemotronHForCausalLM)

    fresh_config = ModelConfig(pretrained_config=config, quant_config=quant_config)
    fresh_spec = fresh_config.get_recurrent_state_spec()
    assert fresh_spec is not None
    assert model_config.get_recurrent_state_spec() == fresh_spec
    assert model_config.get_num_mamba_layers() == fresh_config.get_num_mamba_layers() == 2


class _ConfigReads(SimpleNamespace):
    def __init__(self, config: SimpleNamespace):
        self._reads: set[str] = set()
        super().__init__(
            **{
                name: _ConfigReads(value) if isinstance(value, SimpleNamespace) else value
                for name, value in vars(config).items()
            }
        )

    def __getattribute__(self, name: str):
        if not name.startswith("_"):
            self._reads.add(name)
        return super().__getattribute__(name)

    def _accessed_fields(self, prefix: str = ""):
        values = vars(self)
        for name in sorted(self._reads):
            if name in ("text_config", "llm_config") and name not in values:
                continue
            path = f"{prefix}{name}"
            yield self, name, path
            child = values.get(name)
            if isinstance(child, _ConfigReads):
                yield from child._accessed_fields(f"{path}.")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config",
    [pytest.param(_text_config(family), id=family) for family in _TEXT_MODELS]
    + [pytest.param(_wrapper_config(arch, mirrored=False), id=arch) for arch in _WRAPPERS],
)
def test_recurrent_spec_fingerprint_covers_declaration_fields(config, monkeypatch):
    from tensorrt_llm._torch.model_config import _recurrent_spec_cache_fingerprint

    tracked = _ConfigReads(config)
    quant_config = QuantConfig()
    assert resolve_recurrent_state_spec(tracked, quant_config=quant_config) is not None
    fields = list(tracked._accessed_fields())
    assert fields
    original = _recurrent_spec_cache_fingerprint(tracked, quant_config)

    for owner, name, path in fields:
        with monkeypatch.context() as patch:
            replacement = ["UnknownRecurrentArchitecture"] if name == "architectures" else object()
            patch.setattr(owner, name, replacement, raising=False)
            assert _recurrent_spec_cache_fingerprint(tracked, quant_config) != original, path


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("family", "field", "value"),
    [
        ("nemotron", "conv_kernel", 5),
        ("gdn", "linear_conv_kernel_dim", 5),
        ("qwen4", "ple_conv_kernel_size", 3),
        ("kimi", "linear_attn_config", {"short_conv_kernel_size": 5}),
        ("glm", "linear_attn_config", {"short_conv_kernel_size": 5}),
        ("shortcut", "gdp_conv_kernel", 5),
    ],
)
def test_recurrent_spec_cache_refreshes_after_family_geometry_change(family, field, value):
    config = _text_config(family)
    quant_config = QuantConfig()
    model_config = ModelConfig(pretrained_config=config, quant_config=quant_config)
    original = model_config.get_recurrent_state_spec()

    current_value = getattr(config, field)
    if isinstance(current_value, dict):
        current_value.update(value)
    else:
        setattr(config, field, value)

    expected = resolve_recurrent_state_spec(config, quant_config=quant_config)
    assert expected is not None and expected != original
    assert model_config.get_recurrent_state_spec() == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("family", sorted(_MANAGER_LAYOUT))
@pytest.mark.parametrize(
    "mapping",
    [
        Mapping(),
        Mapping(world_size=2, tp_size=2),
        Mapping(world_size=2, tp_size=2, enable_attention_dp=True),
    ],
    ids=["tp1", "tp2", "tp2_adp"],
)
def test_resolve_mamba_base_geometry_and_layout_match_params(family, mapping):
    config = _text_config(family)
    quant_config = QuantConfig()
    spec = resolve_recurrent_state_spec(config, quant_config=quant_config)
    params = _FAMILY_CACHE_PARAMS[family](config, quant_config=quant_config)
    num_shards = mamba_effective_tp_size(mapping)

    geometry = resolve_mamba_base_geometry(spec, mapping)
    conv_dtype, ssm_dtype, layouts = _MANAGER_LAYOUT[family]
    expected_conv_shape, expected_sections, expected_ssm_shape = layouts[num_shards]

    assert geometry.conv_state_shape == expected_conv_shape
    assert geometry.conv_section_dims == expected_sections
    assert geometry.ssm_state_shape == expected_ssm_shape
    assert geometry.conv_state_dtype == conv_dtype
    assert geometry.ssm_state_dtype == ssm_dtype
    assert geometry.global_n_groups == params.n_groups
    assert geometry.n_groups_per_rank == params.n_groups // num_shards
    assert geometry.base_state_bytes_per_layer == params.get_states_bytes_per_layer(mapping)

    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    assert (mamba_mask, attn_mask) == params.get_layer_masks()
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
    )
    assert layout.conv_state_shape == geometry.conv_state_shape
    assert layout.ssm_state_shape == geometry.ssm_state_shape
    assert layout.conv_section_dims == geometry.conv_section_dims
    assert layout.conv_bytes == geometry.conv_bytes
    assert layout.ssm_bytes == geometry.ssm_bytes
    assert layout.base_state_bytes_per_layer == geometry.base_state_bytes_per_layer
    assert layout.global_n_groups == params.n_groups
    expected_conv_layout = {"nemotron": "x_b_c", "gdn": "q_k_v", "qwen4": "q_k_v"}.get(family)
    assert layout.conv_state_layout == expected_conv_layout


@pytest.mark.cpu_only
def test_v2_constructor_requires_exactly_one_of_state_layout_or_mamba_params():
    config = _text_config("nemotron")
    spec = resolve_recurrent_state_spec(config, quant_config=QuantConfig())
    params = extract_mamba_kv_cache_params(config, quant_config=QuantConfig())
    mapping = Mapping()
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
    )
    common_kwargs = dict(
        kv_cache_config=_kv_cache_config(),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=16,
        tokens_per_block=64,
        max_seq_len=2048,
        max_batch_size=4,
        mapping=mapping,
        dtype=DataType.BF16,
        layer_mask=attn_mask,
    )

    with pytest.raises(ValueError, match="exactly one of 'state_layout' or 'mamba_params'"):
        MambaHybridCacheManagerV2(**common_kwargs)

    with pytest.raises(ValueError, match="exactly one of 'state_layout' or 'mamba_params'"):
        MambaHybridCacheManagerV2(
            state_layout=layout,
            mamba_params=params,
            **common_kwargs,
        )

    with pytest.raises(ValueError, match="conv_state_layout"):
        MambaHybridCacheManagerV2(
            state_layout=layout,
            conv_state_layout="q_k_v",
            **common_kwargs,
        )

    # A layout without attention_layer_mask rejects omitted layer_mask instead of dropping attention.
    layout_no_attn_mask = replace(layout, attention_layer_mask=None)
    kwargs_no_layer_mask = {k: v for k, v in common_kwargs.items() if k != "layer_mask"}
    with pytest.raises(ValueError, match="layer_mask is required"):
        MambaHybridCacheManagerV2(
            state_layout=layout_no_attn_mask,
            **kwargs_no_layer_mask,
        )

    # Mappings differing only in enable_attention_dp have different effective TP shard counts.
    tp2_no_adp = Mapping(world_size=2, tp_size=2, enable_attention_dp=False)
    tp2_adp = Mapping(world_size=2, tp_size=2, enable_attention_dp=True)
    assert tp2_no_adp == tp2_adp  # Mapping.__eq__ omits enable_attention_dp.
    tp2_layout = resolve_mamba_state_layout(
        spec,
        tp2_no_adp,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
    )
    with pytest.raises(ValueError, match="mamba effective TP size"):
        MambaHybridCacheManagerV2(
            state_layout=tp2_layout,
            **{**common_kwargs, "mapping": tp2_adp},
        )

    # Non-int8 encoded SSM storage is also rejected with speculative decoding or disagg.
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    gdn_config = _text_config("gdn")
    gdn_spec = resolve_recurrent_state_spec(gdn_config, quant_config=QuantConfig())
    bf16_encoded_spec = _encoded_ssm_target(
        shape=(16, 8), encoding="packed_bf16", dtype=torch.bfloat16
    ).transform_recurrent_state_spec(gdn_spec, gdn_config)
    gdn_mamba_mask, gdn_attn_mask = resolve_mamba_layer_masks(bf16_encoded_spec)
    bf16_encoded_layout = resolve_mamba_state_layout(
        bf16_encoded_spec,
        mapping,
        mamba_layer_mask=gdn_mamba_mask,
        full_attention_layer_mask=gdn_attn_mask,
        max_batch_size=4,
    )
    with pytest.raises(NotImplementedError, match="Encoded SSM state storage"):
        MambaHybridCacheManagerV2(
            state_layout=bf16_encoded_layout,
            conv_state_layout="q_k_v",
            spec_config=MTPDecodingConfig(num_nextn_predict_layers=1),
            is_disagg=False,
            **{**common_kwargs, "layer_mask": gdn_attn_mask},
        )


@pytest.mark.cpu_only
def test_v2_resolver_rejects_nonstandard_ssm_sharding():
    tp2 = Mapping(world_size=2, tp_size=2)
    conv_plane = StatePlaneSpec(
        role=MambaRole.CONV_STATE,
        shape=(48 * 128 + 2 * 16 * 128, 3),
        dtype=torch.bfloat16,
        shard=PlaneShard(axis=0, sections=(16 * 128, 16 * 128, 48 * 128)),
    )
    std_ssm = StatePlaneSpec(
        role=MambaRole.SSM_STATE,
        shape=(48, 128, 128),
        dtype=torch.bfloat16,
        shard=PlaneShard(axis=0),
    )
    unsharded_ssm = StatePlaneSpec(
        role=MambaRole.SSM_STATE,
        shape=(48, 128, 128),
        dtype=torch.bfloat16,
        shard=PlaneShard(),
    )
    std_spec = RecurrentStateSpec(
        layers=(
            LayerStateSpec(LayerKind.RECURRENT, (conv_plane, std_ssm)),
            LayerStateSpec(LayerKind.ATTENTION),
        )
    )
    unsharded_spec = RecurrentStateSpec(
        layers=(
            LayerStateSpec(LayerKind.RECURRENT, (conv_plane, unsharded_ssm)),
            LayerStateSpec(LayerKind.ATTENTION),
        )
    )
    encoded_conv = StatePlaneSpec(
        role=MambaRole.CONV_STATE,
        shape=(48 * 128 + 2 * 16 * 128, 3),
        dtype=torch.bfloat16,
        shard=PlaneShard(axis=0, sections=(16 * 128, 16 * 128, 48 * 128)),
        encoding="conv_q8",
    )
    encoded_conv_spec = RecurrentStateSpec(
        layers=(
            LayerStateSpec(LayerKind.RECURRENT, (encoded_conv, std_ssm)),
            LayerStateSpec(LayerKind.ATTENTION),
        )
    )
    assert resolve_mamba_base_geometry(std_spec, tp2).ssm_state_shape == (24, 128, 128)
    with pytest.raises(ValueError, match="cannot express the base state"):
        resolve_mamba_base_geometry(unsharded_spec, tp2)
    with pytest.raises(ValueError, match="cannot express the base state"):
        resolve_mamba_base_geometry(encoded_conv_spec, tp2)


@skip_no_cuda
@pytest.mark.parametrize("family", ["nemotron", "gdn", "kimi"])
def test_v2_constructor_state_layout_matches_mamba_params(family):
    config = _text_config(family)
    quant_config = QuantConfig()
    model_config = ModelConfig(pretrained_config=config, quant_config=quant_config)
    spec = model_config.get_recurrent_state_spec()
    params = extract_mamba_kv_cache_params(model_config)
    mapping = Mapping()
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
        num_reserved_index_slots=3,
    )
    assert layout.state_index_capacity == 7
    manager_cls = _FAMILY_MANAGERS[family]
    common_kwargs = dict(
        kv_cache_config=_kv_cache_config(),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=16,
        tokens_per_block=64,
        max_seq_len=2048,
        max_batch_size=4,
        mapping=mapping,
        dtype=DataType.BF16,
        layer_mask=attn_mask,
        model_config=model_config,
    )
    with ExitStack() as stack:
        # Passing state_layout without repeating num_reserved_index_slots preserves its capacity.
        mgr_from_layout = manager_cls(state_layout=layout, **common_kwargs)
        stack.callback(mgr_from_layout.shutdown)
        mgr_from_params = manager_cls(
            mamba_params=params, num_reserved_index_slots=3, **common_kwargs
        )
        stack.callback(mgr_from_params.shutdown)
        # Omitting layer_mask on the state_layout path uses layout.attention_layer_mask.
        mgr_omitted_mask = manager_cls(
            state_layout=layout,
            **{k: v for k, v in common_kwargs.items() if k != "layer_mask"},
        )
        stack.callback(mgr_omitted_mask.shutdown)

        assert mgr_from_layout._state_layout == mgr_from_params._state_layout
        assert mgr_from_layout._state_layout.state_index_capacity == 7
        assert mgr_omitted_mask._state_layout == mgr_from_layout._state_layout
        assert mgr_from_layout.conv_state_shape == mgr_from_params.conv_state_shape
        assert mgr_from_layout.ssm_state_shape == mgr_from_params.ssm_state_shape
        assert mgr_from_layout.conv_section_dims == mgr_from_params.conv_section_dims
        assert mgr_from_layout.conv_bytes == mgr_from_params.conv_bytes
        assert mgr_from_layout.ssm_bytes == mgr_from_params.ssm_bytes
        assert mgr_from_layout._global_n_groups == mgr_from_params._global_n_groups
        assert mgr_from_layout._n_groups_per_rank == mgr_from_params._n_groups_per_rank
        assert isinstance(mgr_from_layout.conv_state_shape, list)
        assert isinstance(mgr_from_layout.ssm_state_shape, list)
        assert isinstance(mgr_from_layout.conv_section_dims, list)
        assert mgr_from_layout._min_reserved_dummy_slots == 3
        assert mgr_from_params._min_reserved_dummy_slots == 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("explicit", [0, 3])
def test_state_layout_keeps_explicit_reservation_apart_from_padding_dummies(explicit):
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    # At max_batch_size=2 the schedule reaches draft lengths {4, 2}: two padding dummies.
    spec_config = MTPDecodingConfig(max_draft_len=4, draft_len_schedule={1: 4, 2: 2})
    spec = resolve_recurrent_state_spec(_text_config("nemotron"), quant_config=QuantConfig())
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        Mapping(),
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=2,
        spec_config=spec_config,
        num_reserved_index_slots=explicit,
    )
    assert layout.state_index_capacity == 2 + max(2, explicit)
    assert layout.num_reserved_index_slots == explicit


@skip_no_cuda
@pytest.mark.parametrize("explicit", [0, 3])
def test_v2_manager_floors_quota_search_at_explicit_reservation_only(explicit):
    config = _text_config("nemotron")
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    spec = model_config.get_recurrent_state_spec()
    mapping = Mapping()
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
        num_reserved_index_slots=explicit,
    )
    manager = NemotronHybridCacheManager(
        state_layout=layout,
        kv_cache_config=_kv_cache_config(),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=16,
        tokens_per_block=64,
        max_seq_len=2048,
        max_batch_size=4,
        mapping=mapping,
        dtype=DataType.BF16,
        layer_mask=attn_mask,
        model_config=model_config,
    )
    try:
        # Without a speculative config the manager pads with one dummy slot of its own.
        assert manager._num_reserved_dummy_slots == max(1, explicit)
        assert manager._min_reserved_dummy_slots == explicit
        assert manager._state_layout.num_reserved_index_slots == explicit
    finally:
        manager.shutdown()


@skip_no_cuda
def test_kimi_appended_draft_layers_work_with_state_layout():
    config = _text_config("kimi")
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    spec = model_config.get_recurrent_state_spec()
    mapping = Mapping()
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
    )
    draft_spec = KVCacheLayerSpec(
        global_layer_id=len(mamba_mask),
        owner=KVCacheLayerOwner.DRAFT,
        dtype=DataType.BF16,
        num_kv_heads=1,
        head_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        buffer_roles=(Role.KEY,),
    )
    manager = KimiK3HybridCacheManager(
        state_layout=layout,
        kv_cache_config=_kv_cache_config(),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=16,
        tokens_per_block=64,
        max_seq_len=2048,
        max_batch_size=4,
        mapping=mapping,
        dtype=DataType.BF16,
        layer_mask=attn_mask,
        model_config=model_config,
        layer_specs=[draft_spec],
    )
    try:
        assert len(manager._state_layout.layer_mask) == len(mamba_mask) + 1
        assert manager._state_layout.layer_mask[-1] is False
        assert manager._state_layout.mamba_pp_layers == (0, 2)
        assert len(mamba_mask) in manager._state_layout.pp_layers
    finally:
        manager.shutdown()


def _encoded_ssm_target(
    shape: tuple[int, int] = (260, 128),
    encoding: str = "q8_test",
    dtype: torch.dtype = torch.int8,
) -> type:
    @staticmethod
    def transform_recurrent_state_spec(spec, pretrained_config, *, quant_config=None):
        del pretrained_config, quant_config
        ssm_planes = spec.planes_for_role(MambaRole.SSM_STATE)
        if not ssm_planes or any(plane.dtype != dtype for plane in ssm_planes):
            return spec
        return spec.with_plane_storage(
            MambaRole.SSM_STATE,
            per_shard_shape=shape,
            dtype=dtype,
            encoding=encoding,
        )

    return type(
        "EncodedSsmTarget",
        (),
        {"transform_recurrent_state_spec": transform_recurrent_state_spec},
    )


@pytest.mark.cpu_only
def test_target_encoded_plane_flows_through_spec_geometry_and_estimation():
    config = _text_config("gdn")
    quant_config = QuantConfig(mamba_ssm_cache_dtype="int8")
    target = _encoded_ssm_target(shape=(260, 128), encoding="q8_test")
    model_config = ModelConfig(
        pretrained_config=config,
        quant_config=quant_config,
        modeling_v2_target=target,
    )
    spec = model_config.get_recurrent_state_spec()
    assert spec is not None
    _, ssm_plane = _base_planes(spec.layers[0])
    assert ssm_plane.dtype == torch.int8
    assert ssm_plane.shape == (config.linear_num_value_heads, 260, 128)
    assert ssm_plane.logical_shape == (
        config.linear_num_value_heads,
        config.linear_value_head_dim,
        config.linear_key_head_dim,
    )
    assert ssm_plane.encoding == "q8_test"
    mapping = Mapping()

    base_geom = resolve_mamba_base_geometry(spec, mapping)
    params = extract_mamba_kv_cache_params(model_config)
    assert params.ssm_state_encoding == "q8_test"
    assert params.ssm_state_storage_shape == (260, 128)
    assert base_geom.ssm_state_encoding == "q8_test"
    assert base_geom.ssm_state_shape == (config.linear_num_value_heads, 260, 128)
    assert base_geom.ssm_state_shape == ssm_plane.local_shape(mamba_effective_tp_size(mapping))
    assert base_geom.base_state_bytes_per_layer == params.get_states_bytes_per_layer(mapping)

    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
    )
    assert layout.ssm_state_encoding == "q8_test"
    assert layout.ssm_state_shape == (config.linear_num_value_heads, 260, 128)
    assert layout.base_state_bytes_per_layer == params.get_states_bytes_per_layer(mapping)

    # Round-trip through mamba_params preserves encoding, physical shape, and logical shape.
    round_tripped_spec = recurrent_state_spec_from_mamba_params(params, conv_sections="q_k_v")
    assert round_tripped_spec == spec
    assert mamba_params_from_recurrent_state_spec(round_tripped_spec) == params

    # Switching modeling_v2_target invalidates the cached spec.
    alt_target = _encoded_ssm_target(shape=(264, 128), encoding="q8_alt")
    model_config.modeling_v2_target = alt_target
    updated_spec = model_config.get_recurrent_state_spec()
    assert updated_spec is not None and updated_spec is not spec
    _, updated_ssm = _base_planes(updated_spec.layers[0])
    assert updated_ssm.shape == (config.linear_num_value_heads, 264, 128)
    assert updated_ssm.encoding == "q8_alt"
    model_config.modeling_v2_target = target

    # Stub config carrying modeling_v2_target flows through get_model_config_recurrent_state_spec.
    stub = SimpleNamespace(
        pretrained_config=config,
        quant_config=quant_config,
        modeling_v2_target=target,
    )
    stub_spec = get_model_config_recurrent_state_spec(stub)
    assert stub_spec == spec

    # A modeling_v2_target that leaves get_recurrent_state_spec returning None falls back to the
    # registered architecture class.
    passthrough_target = type(
        "PassthroughTarget",
        (),
        {"get_recurrent_state_spec": staticmethod(lambda cfg, *, quant_config=None: None)},
    )
    passthrough_config = ModelConfig(
        pretrained_config=config,
        quant_config=QuantConfig(),
        modeling_v2_target=passthrough_target,
    )
    assert passthrough_config.get_recurrent_state_spec() == resolve_recurrent_state_spec(
        config, quant_config=QuantConfig()
    )

    # Plane validation rejects logical_shape without encoding and empty encoding.
    with pytest.raises(ValueError, match="without an encoding"):
        StatePlaneSpec(
            role=MambaRole.SSM_STATE,
            shape=(4, 260, 128),
            dtype=torch.int8,
            shard=PlaneShard(axis=0),
            logical_shape=(4, 128, 128),
        )
    with pytest.raises(ValueError, match="non-empty string"):
        StatePlaneSpec(
            role=MambaRole.SSM_STATE,
            shape=(4, 260, 128),
            dtype=torch.int8,
            shard=PlaneShard(axis=0),
            encoding="",
        )

    kv_cfg = KvCacheConfig(max_tokens=1024, enable_block_reuse=False)
    slope_with_geom, intercept_with_geom = Qwen35HybridCacheManager.get_cache_size_per_token(
        model_config,
        mapping,
        max_batch_size=2,
        kv_cache_config=kv_cfg,
        tokens_per_block=64,
        max_seq_len=512,
        spec_config=None,
    )
    default_model_config = ModelConfig(
        pretrained_config=config,
        quant_config=QuantConfig(mamba_ssm_cache_dtype="int8"),
    )
    slope_no_geom, intercept_no_geom = Qwen35HybridCacheManager.get_cache_size_per_token(
        default_model_config,
        mapping,
        max_batch_size=2,
        kv_cache_config=kv_cfg,
        tokens_per_block=64,
        max_seq_len=512,
        spec_config=None,
    )
    assert slope_with_geom == slope_no_geom
    # 2 recurrent layers, 3 fixed slots (max_batch_size=2 + 1 dummy): packed int8 vs unpacked int8.
    expected_per_layer_delta = config.linear_num_value_heads * (
        260 * 128 - config.linear_value_head_dim * config.linear_key_head_dim
    )
    assert intercept_with_geom - intercept_no_geom == 3 * 2 * expected_per_layer_delta


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("family", "expected_auto_dtype"),
    [
        ("nemotron", torch.bfloat16),
        ("gdn", torch.bfloat16),
        ("qwen4", torch.bfloat16),
        ("kimi", torch.float32),
        ("glm", torch.float32),
        ("shortcut", torch.float32),
    ],
)
def test_validate_and_set_mamba_ssm_cache_dtype_auto_across_families(family, expected_auto_dtype):
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    config = _text_config(family)
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    validate_and_set_mamba_ssm_cache_dtype(model_config, "auto")
    assert model_config.quant_config.mamba_ssm_cache_dtype == expected_auto_dtype

    spec = model_config.get_recurrent_state_spec()
    assert spec is not None
    ssm_planes = spec.planes_for_role(MambaRole.SSM_STATE)
    assert len(ssm_planes) == 2
    assert all(plane.dtype == expected_auto_dtype for plane in ssm_planes)


@pytest.mark.cpu_only
def test_registered_model_keeps_checkpoint_policy_without_a_dtype_override(monkeypatch):
    from tensorrt_llm._torch.models.modeling_glm5_next import Glm5NextForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    class CustomGlm(DecoderModelForCausalLM):
        get_recurrent_state_spec = staticmethod(Glm5NextForCausalLM.get_recurrent_state_spec)

    monkeypatch.setitem(MODEL_CLASS_MAPPING, "CustomGlm", CustomGlm)
    config = _text_config("glm", architecture="CustomGlm")
    model = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    validate_and_set_mamba_ssm_cache_dtype(model, "float16")
    assert model.quant_config.mamba_ssm_cache_dtype == torch.float32
    with pytest.raises(ValueError, match="GLM5-next KDA recurrent-state cache supports float32"):
        validate_and_set_mamba_ssm_cache_dtype(model, "int8")
    assert model.quant_config.mamba_ssm_cache_dtype == torch.float32


@pytest.mark.cpu_only
@pytest.mark.parametrize("quant_cls", [QuantConfig, SimpleNamespace])
def test_recurrent_cache_policy_receives_rounding_during_plane_validation(monkeypatch, quant_cls):
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    class RoundedGdn(Qwen3NextForCausalLM):
        @staticmethod
        def get_recurrent_state_dtype(
            pretrained_config: object,
            requested_dtype: torch.dtype | None,
            stochastic_rounding: bool,
        ) -> torch.dtype | None:
            if requested_dtype == torch.float16 and not stochastic_rounding:
                raise ValueError("FP16 state requires stochastic rounding")
            return None  # Validate the request without choosing a dtype.

    monkeypatch.setitem(MODEL_CLASS_MAPPING, "RoundedGdn", RoundedGdn)
    config = _text_config("gdn", architecture="RoundedGdn")
    quant = quant_cls(mamba_ssm_cache_dtype=None, mamba_ssm_stochastic_rounding=False)
    model = ModelConfig(pretrained_config=config, quant_config=quant)
    validate_and_set_mamba_ssm_cache_dtype(model, "float16", mamba_ssm_stochastic_rounding=True)
    assert quant.mamba_ssm_cache_dtype == torch.float16
    spec = model.get_recurrent_state_spec()
    assert spec is not None
    assert _base_planes(spec.layers[0])[1].dtype == torch.float16
    assert quant.mamba_ssm_stochastic_rounding is True
    quant.mamba_ssm_stochastic_rounding = False
    with pytest.raises(ValueError, match="FP16 state requires stochastic rounding"):
        model.get_recurrent_state_spec()


def _default_fp32(
    pretrained_config: object, requested_dtype: torch.dtype | None, stochastic_rounding: bool
) -> torch.dtype:
    return requested_dtype or torch.float32


def _register_fp32_decoder(monkeypatch: pytest.MonkeyPatch, text: SimpleNamespace) -> None:
    decoder = resolve_model_class(text)
    assert decoder is not None
    custom = type(
        "CustomDecoder", (decoder,), {"get_recurrent_state_dtype": staticmethod(_default_fp32)}
    )
    monkeypatch.setitem(MODEL_CLASS_MAPPING, text.architectures[0], custom)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "architecture",
    [
        "MiniCPMV4_6ForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "NemotronH_Nano_VL_V2",
    ],
)
def test_wrapper_uses_the_selected_text_models_cache_dtype(monkeypatch, architecture):
    from tensorrt_llm._torch.pyexecutor.config_utils import resolve_auto_ssm_cache_dtype
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    config = _wrapper_config(architecture, mirrored=False)
    text = getattr(config, _WRAPPERS[architecture][2])
    config.mamba_ssm_cache_dtype = "float16"
    text.mamba_ssm_cache_dtype = "bfloat16"
    assert resolve_auto_ssm_cache_dtype(config, torch.bfloat16) == torch.float16
    del config.mamba_ssm_cache_dtype
    _register_fp32_decoder(monkeypatch, text)
    model = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    validate_and_set_mamba_ssm_cache_dtype(model, "auto")
    assert model.quant_config.mamba_ssm_cache_dtype == torch.float32
    spec = model.get_recurrent_state_spec()
    assert spec is not None
    assert resolve_mamba_base_geometry(spec, model.mapping).ssm_state_dtype == torch.float32


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "architecture", ["Qwen3_5ForConditionalGeneration", "NemotronH_Nano_VL_V2"]
)
@pytest.mark.parametrize(
    "outer_cache, inner_cache, inner_dtype, requested, expected",
    [
        ("auto", "float32", torch.bfloat16, "auto", torch.float32),
        ("bfloat16", "float32", torch.float32, "auto", torch.bfloat16),
        (None, "auto", torch.bfloat16, "auto", torch.bfloat16),
        (None, None, None, "auto", torch.float16),
        ("float32", "float16", torch.float32, "bfloat16", torch.bfloat16),
    ],
)
def test_wrapper_cache_dtype_follows_the_selected_decoder(
    architecture: str,
    outer_cache: str | None,
    inner_cache: str | None,
    inner_dtype: torch.dtype | None,
    requested: str,
    expected: torch.dtype,
) -> None:
    from tensorrt_llm._torch.pyexecutor.model_loader import (
        effective_mamba_ssm_cache_dtype,
        validate_and_set_mamba_ssm_cache_dtype,
    )

    config = _wrapper_config(architecture, mirrored=False)
    text = getattr(config, _WRAPPERS[architecture][2])
    if architecture == "NemotronH_Nano_VL_V2":
        config.text_config = SimpleNamespace(mamba_ssm_cache_dtype="float32")
    config.dtype = config.torch_dtype = torch.float16
    text.dtype = text.torch_dtype = inner_dtype
    config.mamba_ssm_cache_dtype = outer_cache
    text.mamba_ssm_cache_dtype = inner_cache
    model = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    assert effective_mamba_ssm_cache_dtype(model, requested) == expected
    validate_and_set_mamba_ssm_cache_dtype(model, requested)
    assert model.quant_config.mamba_ssm_cache_dtype == expected
    spec = model.get_recurrent_state_spec()
    assert spec is not None
    conv, ssm = _base_planes(spec.layers[0])
    assert ssm.dtype == expected
    assert conv.dtype == (inner_dtype or torch.bfloat16)


@pytest.mark.cpu_only
@pytest.mark.parametrize("registration", ["model", "text_config", "llm_config", "routing"])
def test_recurrent_spec_refreshes_after_dtype_policy_registration(monkeypatch, registration):
    from tensorrt_llm._torch.modeling_v2 import _router_index

    if registration == "text_config":
        config = _wrapper_config("Qwen3_5ForConditionalGeneration", mirrored=False)
    elif registration == "llm_config":
        config = _wrapper_config("NemotronH_Nano_VL_V2", mirrored=False)
    else:
        config = _text_config("gdn", architecture="Qwen3NextForCausalLM")
    text = getattr(config, registration, config)
    if registration == "routing":
        text.model_type = "late_registered_dtype"
    model = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    before = model.get_recurrent_state_spec()
    assert before is not None
    assert _base_planes(before.layers[0])[1].dtype == torch.bfloat16

    if registration == "routing":
        monkeypatch.setattr(
            _router_index, "_RECURRENT_STATE_DTYPES", _router_index._RECURRENT_STATE_DTYPES.copy()
        )
        _router_index.recurrent_state_dtypes(text.model_type)(_default_fp32)
    else:
        _register_fp32_decoder(monkeypatch, text)
    fresh = ModelConfig(
        pretrained_config=config, quant_config=QuantConfig()
    ).get_recurrent_state_spec()
    assert fresh is not None
    assert _base_planes(fresh.layers[0])[1].dtype == torch.float32
    assert model.get_recurrent_state_spec() == fresh


@pytest.mark.cpu_only
@pytest.mark.parametrize("wrapper", [False, True])
def test_glm_cache_policy_accepts_model_hook_keywords(wrapper):
    config = (
        _wrapper_config("Glm5NextForConditionalGeneration", mirrored=False)
        if wrapper
        else _text_config("glm")
    )
    model_cls = resolve_model_class(config)
    assert model_cls is not None
    assert (
        model_cls.get_recurrent_state_dtype(
            pretrained_config=config, requested_dtype=None, stochastic_rounding=False
        )
        == torch.float32
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("model_type", ["kimi_k3", "kimi_k31", None])
def test_kimi_wrapper_rejects_stochastic_rounding_before_updating_the_cache(
    model_type: str | None,
) -> None:
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    config = _wrapper_config("KimiK3ForConditionalGeneration", mirrored=False)
    if model_type != "kimi_k3":
        config.architectures = ["KimiK31ForConditionalGeneration"]
        if model_type is None:
            del config.model_type
            del config.text_config.model_type
        else:
            config.model_type = model_type
    config.text_config.mamba_ssm_cache_dtype = "bfloat16"
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    validate_and_set_mamba_ssm_cache_dtype(model_config, "auto")
    assert model_config.quant_config.mamba_ssm_cache_dtype == torch.float32

    with pytest.raises(ValueError, match="mamba_ssm_stochastic_rounding is not supported"):
        validate_and_set_mamba_ssm_cache_dtype(model_config, "bfloat16", True)
    assert model_config.quant_config.mamba_ssm_cache_dtype == torch.float32

    validate_and_set_mamba_ssm_cache_dtype(model_config, "bfloat16")
    assert model_config.quant_config.mamba_ssm_cache_dtype == torch.bfloat16
    if model_type == "kimi_k3":
        spec = model_config.get_recurrent_state_spec()
        assert spec is not None
        assert (
            resolve_mamba_base_geometry(spec, model_config.mapping).ssm_state_dtype
            == torch.bfloat16
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backbone, expected",
    [("attention_only", torch.bfloat16), ("other_model", torch.bfloat16), ("flat", torch.float32)],
)
def test_untyped_kimi_k31_requires_a_kda_backbone(backbone: str, expected: torch.dtype) -> None:
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    text = _text_config("kimi", recurrent=backbone != "attention_only")
    if backbone == "other_model":
        text.model_type = "other_model"
    if backbone == "flat":
        del text.model_type
        config = text
    else:
        config = SimpleNamespace(text_config=text, torch_dtype=torch.bfloat16)
    config.architectures = ["KimiK31ForConditionalGeneration"]
    model = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    validate_and_set_mamba_ssm_cache_dtype(model, "auto")
    assert model.quant_config.mamba_ssm_cache_dtype == expected


@pytest.mark.cpu_only
def test_shortcut_architecture_supplies_a_policy_only_without_model_type() -> None:
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    config = _text_config("shortcut")
    config.model_type = "other_model"
    model = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    initial = model.get_recurrent_state_spec()
    assert initial is not None
    assert _base_planes(initial.layers[0])[1].dtype == torch.bfloat16
    del config.model_type
    refreshed = model.get_recurrent_state_spec()
    assert refreshed is not None
    assert _base_planes(refreshed.layers[0])[1].dtype == torch.float32
    validate_and_set_mamba_ssm_cache_dtype(model, "auto")
    assert model.quant_config.mamba_ssm_cache_dtype == torch.float32
    config.mamba_ssm_cache_dtype = "bfloat16"
    validate_and_set_mamba_ssm_cache_dtype(model, "auto")
    assert model.quant_config.mamba_ssm_cache_dtype == torch.bfloat16


@pytest.mark.cpu_only
@pytest.mark.parametrize("family", ["kimi", "glm", "shortcut"])
def test_recurrent_dtype_before_architecture_resolution(family: str) -> None:
    from tensorrt_llm._torch.modeling_v2._router_index import get_recurrent_state_dtype_policy
    from tensorrt_llm._torch.pyexecutor.config_utils import resolve_auto_ssm_cache_dtype

    config = _text_config(family)
    config.architectures = None
    assert resolve_auto_ssm_cache_dtype(config, torch.float16) == torch.float32
    policy = get_recurrent_state_dtype_policy(pretrained_config=config)
    assert policy is not None
    assert (
        policy(pretrained_config=config, requested_dtype=None, stochastic_rounding=False)
        == torch.float32
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "wrapper, requested_dtype", [(False, "bfloat16"), (False, "float16"), (True, "float16")]
)
def test_glm5_next_legacy_ssm_cache_dtype_resolves_to_float32(
    wrapper: bool, requested_dtype: str
) -> None:
    from tensorrt_llm._torch.pyexecutor.model_loader import (
        effective_mamba_ssm_cache_dtype,
        validate_and_set_mamba_ssm_cache_dtype,
    )

    config = (
        _wrapper_config("Glm5NextForConditionalGeneration", mirrored=False)
        if wrapper
        else _text_config("glm")
    )
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    assert effective_mamba_ssm_cache_dtype(model_config, requested_dtype) == getattr(
        torch, requested_dtype
    )
    validate_and_set_mamba_ssm_cache_dtype(model_config, requested_dtype)
    assert model_config.quant_config.mamba_ssm_cache_dtype == torch.float32

    spec = model_config.get_recurrent_state_spec()
    assert spec is not None
    assert resolve_mamba_base_geometry(spec, model_config.mapping).ssm_state_dtype == torch.float32


@pytest.mark.cpu_only
def test_glm5_next_rejects_int8_ssm_cache_dtype():
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    config = _text_config("glm")
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    with pytest.raises(
        ValueError,
        match="GLM5-next KDA recurrent-state cache supports float32.*Use 'auto' or 'float32'",
    ):
        validate_and_set_mamba_ssm_cache_dtype(model_config, "int8")
    assert model_config.quant_config.mamba_ssm_cache_dtype is None


@pytest.mark.cpu_only
def test_state_layout_disagg_rejects_indivisible_conv_sections():
    config = _text_config("nemotron")
    # Global sections (40, 6, 6): total 52 is divisible by TP=4, while B/C sections are not.
    config.mamba_num_heads = 4
    config.mamba_head_dim = 10
    config.n_groups = 1
    config.ssm_state_size = 6
    spec = resolve_recurrent_state_spec(config, quant_config=QuantConfig())
    mapping = Mapping(world_size=4, tp_size=4)
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=4,
        is_disagg=False,
    )
    assert sum(layout.conv_section_dims) != layout.conv_state_shape[0]
    with pytest.raises(ValueError, match="divisible by tp_size"):
        MambaHybridCacheManagerV2(
            state_layout=layout,
            kv_cache_config=_kv_cache_config(),
            kv_cache_type=CacheTypeCpp.SELF,
            num_kv_heads=4,
            head_dim=16,
            tokens_per_block=64,
            max_seq_len=2048,
            max_batch_size=4,
            mapping=mapping,
            dtype=DataType.BF16,
            layer_mask=attn_mask,
            is_disagg=True,
        )


@skip_no_cuda
@pytest.mark.parametrize(
    ("pp_partition", "pp_rank", "expected_pp_layers", "expected_mamba_pp_layers"),
    [
        (None, 0, [0, 1, 2], [0, 2]),
        (None, 1, [3, 4], []),
        ([2, 2], 0, [0, 1], [0]),
        ([2, 2], 1, [2, 3, 4], [2]),
    ],
    ids=["no_partition_rank0", "no_partition_rank1", "base_first_rank0", "base_first_rank1"],
)
def test_kimi_appended_draft_layers_with_pp(
    pp_partition, pp_rank, expected_pp_layers, expected_mamba_pp_layers
):
    config = _text_config("kimi")
    mapping = Mapping(world_size=2, pp_size=2, rank=pp_rank, pp_partition=pp_partition)
    model_config = ModelConfig(
        pretrained_config=config, mapping=mapping, quant_config=QuantConfig()
    )
    draft_layer_id = config.num_hidden_layers
    draft_spec = KVCacheLayerSpec(
        global_layer_id=draft_layer_id,
        owner=KVCacheLayerOwner.DRAFT,
        dtype=DataType.BF16,
        num_kv_heads=1,
        head_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        buffer_roles=(Role.KEY,),
    )
    manager = _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=KimiK3HybridCacheManager,
        mapping=mapping,
        kv_cache_config=_kv_cache_config(),
        tokens_per_block=64,
        max_seq_len=2048,
        max_batch_size=4,
        spec_config=None,
        sparse_attention_config=model_config.sparse_attention_config,
        max_num_tokens=2048,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
        layer_specs=[draft_spec],
    )
    try:
        assert len(manager._state_layout.layer_mask) == config.num_hidden_layers + 1
        assert manager.pp_layers == expected_pp_layers
        assert manager.mamba_pp_layers == expected_mamba_pp_layers
        assert (draft_layer_id in manager.pp_layers) is (pp_rank == 1)
    finally:
        manager.shutdown()


@pytest.mark.cpu_only
def test_model_config_copy_with_and_in_place_field_mutations_invalidate_spec_cache(monkeypatch):
    import tensorrt_llm._torch.models.modeling_utils as modeling_utils_mod

    original_resolve = modeling_utils_mod.resolve_recurrent_state_spec
    calls = 0

    def counting_resolve(pretrained_config, *, quant_config=None):
        nonlocal calls
        calls += 1
        return original_resolve(pretrained_config, quant_config=quant_config)

    monkeypatch.setattr(modeling_utils_mod, "resolve_recurrent_state_spec", counting_resolve)

    config = _text_config("nemotron")
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    model_config._frozen = True

    spec_initial = model_config.get_recurrent_state_spec()
    assert calls == 1

    # copy_with resets the cache so the copy resolves independently (even on a frozen ModelConfig).
    copied = model_config.copy_with(quant_config=QuantConfig(mamba_ssm_cache_dtype="float32"))
    assert copied._recurrent_state_spec_cache is None
    spec_copied = copied.get_recurrent_state_spec()
    assert calls == 2
    assert spec_copied is not spec_initial

    # In-place pattern mutation with the same num_hidden_layers invalidates the cache.
    config.hybrid_override_pattern = "MM**"
    spec_reordered = model_config.get_recurrent_state_spec()
    assert calls == 3
    assert spec_reordered.recurrent_layer_mask == (True, True, False, False)

    # Clearing torch_dtype alone invalidates the cache.
    config.torch_dtype = None
    assert model_config.get_recurrent_state_spec() is not None
    assert calls == 4

    # Setting dtype alone (with torch_dtype already None) invalidates the cache.
    config.dtype = torch.float16
    spec_fp16 = model_config.get_recurrent_state_spec()
    assert calls == 5
    conv_fp16, _ = _base_planes(spec_fp16.layers[0])
    assert conv_fp16.dtype == torch.float16


@pytest.mark.cpu_only
def test_resolve_base_geometry_from_source_honors_default_ssm_dtype():
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        _resolve_base_geometry_from_source,
    )

    params = MambaKVCacheParams(
        state_size=16,
        conv_kernel=4,
        num_heads=4,
        n_groups=4,
        head_dim=16,
        mamba_layer_mask=[True, False],
        target_full_attention_layer_mask=[False, True],
        num_mamba_layers=1,
        num_draft_layers=0,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=None,
    )
    geom = _resolve_base_geometry_from_source(
        params,
        Mapping(),
        conv_state_layout="q_k_v",
        default_ssm_dtype=torch.float32,
    )
    assert geom.ssm_state_dtype == torch.float32
    assert geom.conv_state_dtype == torch.bfloat16


@pytest.mark.cpu_only
def test_replay_estimators_skip_encoded_ssm_storage(monkeypatch):
    import tensorrt_llm._torch.modules.fla.cache_manager as fla_cm_mod
    import tensorrt_llm._torch.modules.mamba.cache_manager as mamba_cm_mod
    from tensorrt_llm._torch.modules.fla.cache_manager import _estimated_gdn_replay_state
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAReplayState
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "1")
    monkeypatch.setattr(fla_cm_mod, "get_sm_version", lambda: 90)
    monkeypatch.setenv("TRTLLM_USE_MAMBA_REPLAY", "1")
    monkeypatch.setattr(mamba_cm_mod, "get_sm_version", lambda: 90)

    spec_config = MTPDecodingConfig(num_nextn_predict_layers=1)
    mapping = Mapping()

    # Use BF16 encoded storage so the dtype gates allow replay on the unencoded control,
    # proving the encoding guard itself suppresses replay estimation.
    bf16_encoded_target = _encoded_ssm_target(
        shape=(16, 8), encoding="packed_bf16_test", dtype=torch.bfloat16
    )

    gdn_config = _text_config("gdn")
    gdn_unencoded = ModelConfig(
        pretrained_config=gdn_config, quant_config=QuantConfig(mamba_ssm_cache_dtype="bfloat16")
    )
    gdn_encoded = ModelConfig(
        pretrained_config=gdn_config,
        quant_config=QuantConfig(mamba_ssm_cache_dtype="bfloat16"),
        modeling_v2_target=bf16_encoded_target,
    )
    geom = resolve_mamba_base_geometry(gdn_encoded.get_recurrent_state_spec(), mapping)
    assert geom.ssm_state_shape == (gdn_config.linear_num_value_heads, 16, 8)
    assert geom.effective_ssm_logical_shape == (
        gdn_config.linear_num_value_heads,
        gdn_config.linear_value_head_dim,
        gdn_config.linear_key_head_dim,
    )
    assert _estimated_gdn_replay_state(gdn_unencoded, mapping, spec_config=spec_config) is not None
    assert _estimated_gdn_replay_state(gdn_encoded, mapping, spec_config=spec_config) is None

    assert (
        KDAReplayState._estimate_selected_replay(
            gdn_unencoded, mapping, spec_config=spec_config, kda_replay_num_spec=1
        )
        is not None
    )
    assert (
        KDAReplayState._estimate_selected_replay(
            gdn_encoded, mapping, spec_config=spec_config, kda_replay_num_spec=1
        )
        is None
    )

    nemotron_config = _text_config("nemotron")
    nemotron_unencoded = ModelConfig(
        pretrained_config=nemotron_config,
        quant_config=QuantConfig(mamba_ssm_cache_dtype="bfloat16"),
    )
    nemotron_encoded = ModelConfig(
        pretrained_config=nemotron_config,
        quant_config=QuantConfig(mamba_ssm_cache_dtype="bfloat16"),
        modeling_v2_target=bf16_encoded_target,
    )
    assert (
        NemotronHybridCacheManager._estimate_replay_bytes_per_slot(
            nemotron_unencoded, mapping, spec_config=spec_config
        )
        > 0
    )
    assert (
        NemotronHybridCacheManager._estimate_replay_bytes_per_slot(
            nemotron_encoded, mapping, spec_config=spec_config
        )
        == 0
    )


@pytest.mark.cpu_only
def test_mamba_kv_cache_params_validates_encoding_and_storage_shape():
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    base = dict(
        state_size=16,
        conv_kernel=4,
        num_heads=4,
        n_groups=2,
        head_dim=8,
        mamba_layer_mask=[True],
        target_full_attention_layer_mask=[False],
        num_mamba_layers=1,
        num_draft_layers=0,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.int8,
    )
    with pytest.raises(ValueError, match="ssm_state_encoding"):
        MambaKVCacheParams(**base, ssm_state_encoding="")
    with pytest.raises(ValueError, match="requires ssm_state_encoding"):
        MambaKVCacheParams(**base, ssm_state_storage_shape=(260, 128))
    with pytest.raises(ValueError, match="two positive dimensions"):
        MambaKVCacheParams(**base, ssm_state_encoding="q8", ssm_state_storage_shape=(0, 128))
    with pytest.raises(ValueError, match="two positive dimensions"):
        MambaKVCacheParams(**base, ssm_state_encoding="q8", ssm_state_storage_shape=(260,))
    valid = MambaKVCacheParams(**base, ssm_state_encoding="q8", ssm_state_storage_shape=(260, 128))
    assert valid.ssm_state_encoding == "q8"
    assert valid.ssm_state_storage_shape == (260, 128)


@skip_no_cuda
def test_v2_state_layout_preserves_int8_ssm_state_encoding_and_guards():
    config = _text_config("gdn")
    quant_config = QuantConfig(mamba_ssm_cache_dtype="int8")
    target = _encoded_ssm_target(shape=(260, 128), encoding="q8_test")
    model_config = ModelConfig(
        pretrained_config=config,
        quant_config=quant_config,
        modeling_v2_target=target,
    )
    spec = model_config.get_recurrent_state_spec()
    mapping = Mapping()
    mamba_mask, attn_mask = resolve_mamba_layer_masks(spec)
    layout = resolve_mamba_state_layout(
        spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=2,
    )
    params = extract_mamba_kv_cache_params(model_config)
    common_kwargs = dict(
        kv_cache_config=_kv_cache_config(),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=16,
        tokens_per_block=64,
        max_seq_len=512,
        max_batch_size=2,
        mapping=mapping,
        dtype=DataType.BF16,
        layer_mask=attn_mask,
        model_config=model_config,
    )
    with ExitStack() as stack:
        # Build through _create_kv_cache_manager so target-aware declaration lookup is exercised.
        mgr_from_factory = _create_manager(model_config, Qwen35HybridCacheManager)
        stack.callback(mgr_from_factory.shutdown)
        mgr_from_layout = Qwen35HybridCacheManager(state_layout=layout, **common_kwargs)
        stack.callback(mgr_from_layout.shutdown)
        mgr_from_params = Qwen35HybridCacheManager(mamba_params=params, **common_kwargs)
        stack.callback(mgr_from_params.shutdown)

        for mgr in (mgr_from_factory, mgr_from_layout, mgr_from_params):
            assert mgr.ssm_state_encoding == "q8_test"
            assert mgr.ssm_state_shape == [config.linear_num_value_heads, 260, 128]
        assert mgr_from_layout.ssm_bytes == mgr_from_params.ssm_bytes
        _, ssm_plane = _base_planes(spec.layers[0])
        num_shards = mamba_effective_tp_size(mapping)
        for mgr in (mgr_from_factory, mgr_from_layout):
            assert (
                tuple(mgr.all_ssm_states[0].shape[1:]),
                mgr.all_ssm_states[0].dtype,
            ) == (ssm_plane.local_shape(num_shards), ssm_plane.dtype)

    unencoded_spec = resolve_recurrent_state_spec(config, quant_config=quant_config)
    layout_without_encoding = resolve_mamba_state_layout(
        unencoded_spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=2,
    )
    with pytest.raises(ValueError, match="target-declared state encoding"):
        Qwen35HybridCacheManager(state_layout=layout_without_encoding, **common_kwargs)

    with pytest.raises(NotImplementedError, match="Encoded SSM state storage"):
        Qwen35HybridCacheManager(state_layout=layout, is_disagg=True, **common_kwargs)

    # Non-int8 encoded SSM planes are also rejected with disagg/speculative decoding.
    bf16_encoded_spec = _encoded_ssm_target(
        shape=(16, 8), encoding="packed_bf16", dtype=torch.bfloat16
    ).transform_recurrent_state_spec(
        resolve_recurrent_state_spec(config, quant_config=QuantConfig()), config
    )
    bf16_encoded_layout = resolve_mamba_state_layout(
        bf16_encoded_spec,
        mapping,
        mamba_layer_mask=mamba_mask,
        full_attention_layer_mask=attn_mask,
        max_batch_size=2,
    )
    with pytest.raises(NotImplementedError, match="Encoded SSM state storage"):
        Qwen35HybridCacheManager(state_layout=bf16_encoded_layout, is_disagg=True, **common_kwargs)


@pytest.mark.cpu_only
def test_with_plane_storage_validation_and_unsharded_plane():
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

    unsharded = StatePlaneSpec(DataRole("CUSTOM_STATE"), (16, 8), torch.bfloat16)
    axis1_plane = StatePlaneSpec(
        DataRole("AXIS1_STATE"), (4, 8, 8), torch.bfloat16, PlaneShard(axis=1)
    )
    spec = RecurrentStateSpec(
        layers=(
            LayerStateSpec(LayerKind.RECURRENT, (_CONV_PLANE, _SSM_PLANE, unsharded, axis1_plane)),
            LayerStateSpec(LayerKind.ATTENTION),
        )
    )

    assert spec.layers[0].plane(MambaRole.SSM_STATE) == _SSM_PLANE
    assert spec.layers[1].plane(MambaRole.SSM_STATE) is None
    assert spec.planes_for_role(MambaRole.SSM_STATE) == (_SSM_PLANE,)

    updated = spec.with_plane_storage(
        DataRole("CUSTOM_STATE"),
        per_shard_shape=(32, 8),
        dtype=torch.int8,
        encoding="custom_packed",
    )
    packed = updated.planes_for_role(DataRole("CUSTOM_STATE"))
    assert len(packed) == 1
    assert packed[0].shape == (32, 8)
    assert packed[0].logical_shape == (16, 8)
    assert packed[0].encoding == "custom_packed"

    with pytest.raises(ValueError, match="No recurrent layer declares"):
        spec.with_plane_storage(
            DataRole("MISSING_ROLE"),
            per_shard_shape=(8, 8),
            dtype=torch.int8,
            encoding="q8",
        )
    with pytest.raises(ValueError, match="sectioned plane"):
        spec.with_plane_storage(
            MambaRole.CONV_STATE,
            per_shard_shape=(3,),
            dtype=torch.int8,
            encoding="q8",
        )
    with pytest.raises(ValueError, match="shard axis None or 0"):
        spec.with_plane_storage(
            DataRole("AXIS1_STATE"),
            per_shard_shape=(8, 8),
            dtype=torch.int8,
            encoding="q8",
        )


@pytest.mark.cpu_only
def test_v2_estimation_reads_recurrent_state_spec_without_extract_mamba_params(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import config_utils

    def _forbid_extract(*args, **kwargs):
        raise AssertionError(
            "V2 estimation should not round-trip through extract_mamba_kv_cache_params"
        )

    monkeypatch.setattr(config_utils, "extract_mamba_kv_cache_params", _forbid_extract)

    config = _text_config("qwen4")
    model_config = ModelConfig(pretrained_config=config, quant_config=QuantConfig())
    mapping = Mapping()
    kv_cfg = KvCacheConfig(max_tokens=1024, enable_block_reuse=False)

    slope, intercept = Qwen4ExpHybridCacheManager.get_cache_size_per_token(
        model_config,
        mapping,
        max_batch_size=2,
        kv_cache_config=kv_cfg,
        tokens_per_block=64,
        max_seq_len=512,
        spec_config=None,
    )
    qwen4_geom = resolve_mamba_base_geometry(model_config.get_recurrent_state_spec(), mapping)
    ple_bytes = _qwen4_exp_ple_state_bytes_per_rank(
        model_config,
        model_config.get_recurrent_state_spec(),
        mapping,
        spec_config=None,
        use_separate_draft_kv_cache=False,
    )
    qwen4_head_dim = config.hidden_size // config.num_attention_heads
    assert slope == 2 * 2 * config.num_key_value_heads * qwen4_head_dim * torch.bfloat16.itemsize
    assert intercept == 3 * (2 * qwen4_geom.base_state_bytes_per_layer + ple_bytes)

    gdn_config = _text_config("gdn")
    gdn_model_config = ModelConfig(
        pretrained_config=gdn_config,
        quant_config=QuantConfig(mamba_ssm_cache_dtype="int8"),
        modeling_v2_target=_encoded_ssm_target(shape=(260, 128), encoding="q8_test"),
    )
    gdn_slope, gdn_intercept = Qwen35HybridCacheManager.get_cache_size_per_token(
        gdn_model_config,
        mapping,
        max_batch_size=2,
        kv_cache_config=kv_cfg,
        tokens_per_block=64,
        max_seq_len=512,
        spec_config=None,
    )
    gdn_geom = resolve_mamba_base_geometry(gdn_model_config.get_recurrent_state_spec(), mapping)
    gdn_head_dim = gdn_config.hidden_size // gdn_config.num_attention_heads
    assert (
        gdn_slope == 2 * 2 * gdn_config.num_key_value_heads * gdn_head_dim * torch.bfloat16.itemsize
    )
    assert gdn_intercept == 3 * 2 * gdn_geom.base_state_bytes_per_layer


@skip_no_cuda
def test_eka_two_requests_across_page_boundary():
    """Exercise real Mamba slots and strided MLA views through the executor."""
    from tensorrt_llm._torch.configs import EkaV1Config

    cfg = EkaV1Config(
        architectures=["EkaV1ForCausalLM"],
        dtype="bfloat16",
        hidden_size=2688,
        vocab_size=256000,
        num_attention_heads=32,
        num_key_value_heads=32,
        num_hidden_layers=6,
        hybrid_override_pattern="MEMEM*",
        kv_lora_rank=256,
        qk_rope_head_dim=64,
        mamba_num_heads=64,
        mamba_head_dim=64,
    )
    config = ModelConfig(pretrained_config=cfg, quant_config=QuantConfig(), mapping=Mapping())
    manager_cls = get_kv_cache_manager_cls(config, _kv_cache_config())
    manager = _create_manager(config, manager_cls)
    try:
        assert isinstance(manager, MambaHybridCacheManagerV2)
        assert manager.get_cache_bytes_per_token() == 640
        slope, _ = manager_cls.get_cache_size_per_token(
            config,
            config.mapping,
            max_batch_size=4,
            kv_cache_config=_kv_cache_config(),
            tokens_per_block=manager.tokens_per_block,
            max_seq_len=2048,
        )
        assert slope == 640
        cache = manager.mamba_layer_cache(0)
        assert cache.conv.shape[1:] == (6144, 3)
        assert cache.temporal.shape[1:] == (64, 64, 128)
        width = manager.tokens_per_block
        pool = manager.get_buffers(5)
        assert pool.shape[1:] == (1, width, 1, 320)
        assert pool.dtype == torch.bfloat16
        requests = manager.add_dummy_requests([11, 12], token_nums=[width + 2, width + 2])
        slots = manager.get_state_indices([11, 12])
        assert slots[0] != slots[1]
        tables = manager.get_batch_cache_indices([11, 12], layer_idx=5)
        for value, slot, table in zip((1, 2), slots, tables, strict=True):
            cache.temporal[slot].fill_(value)
            for token in (width - 1, width, width + 1):
                pool[table[token // width], 0, token % width].fill_(value)
        assert manager.get_state_indices([12, 11]) == slots[::-1]
        manager.free_resources(requests[0])
        manager.add_dummy_requests([13], token_nums=[width + 2])
        survivor, replacement = manager.get_state_indices([12, 13])
        assert survivor != replacement
        cache.temporal[replacement].zero_()
        assert (cache.temporal[survivor] == 2).all()
        old, new = manager.get_batch_cache_indices([12, 13], layer_idx=5)
        for token in (width - 1, width, width + 1):
            block, offset = divmod(token, width)
            pool[new[block], 0, offset].fill_(3)
            assert (pool[old[block], 0, offset] == 2).all()
    finally:
        manager.shutdown()
