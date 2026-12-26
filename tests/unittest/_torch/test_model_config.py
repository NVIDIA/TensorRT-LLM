# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import json
import struct
import types
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.model_config import (
    _DEEPSEEK_V4_BLOCK_ROUTED_EXPERT_WEIGHT_TEMPLATE,
    ModelConfig,
    MoESelection,
)
from tensorrt_llm._torch.moe.fused_moe.moe_resolution import moe_impl_request
from tensorrt_llm._torch.pyexecutor.model_loader import (
    validate_and_set_kv_cache_quant,
    validate_encoder_decoder_kv_cache_config,
)
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    MiniMaxM3SparseAttentionConfig,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig
from tensorrt_llm.quantization.modelopt_config import read_modelopt_quant_config

pytestmark = pytest.mark.cpu_only


def make_pretrained_config(
    *,
    num_attention_heads: int = 16,
    num_key_value_heads=8,
    head_dim: int | None = None,
    num_hidden_layers: int = 1,
    vocab_size: int = 3000,
    is_encoder_decoder: bool = False,
):
    # A minimal config object that provides the attributes used by
    # ModelConfig.get_bindings_model_config().
    hidden_size = head_dim * num_attention_heads
    intermediate_size = hidden_size * 4

    return types.SimpleNamespace(
        architectures=["DummyArchitecture"],
        num_attention_heads=num_attention_heads,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        num_hidden_layers=num_hidden_layers,
        vocab_size=vocab_size,
        torch_dtype=torch.float16,
        is_encoder_decoder=is_encoder_decoder,
    )


@pytest.mark.parametrize(
    "num_key_value_heads",
    [
        pytest.param(8, id="kv_heads_scalar"),
        pytest.param([8, 20], id="kv_heads_per_layer_varied"),
    ],
)
@pytest.mark.parametrize(
    "cp_type,enable_attention_dp", [(CpType.ULYSSES, False), (CpType.HELIX, True)]
)
@pytest.mark.parametrize(
    "mapping_kwargs",
    [
        pytest.param(dict(world_size=8, tp_size=4, cp_size=2), id="inferred_attn_tp"),
        pytest.param(
            dict(world_size=4, tp_size=2, cp_size=2, attn_tp_size=4), id="explicit_attn_tp"
        ),
    ],
)
def test_get_bindings_model_config_attention_dp_attn_tp_override(
    cp_type, enable_attention_dp, mapping_kwargs, num_key_value_heads
):
    mapping = Mapping(
        cp_config={"cp_type": cp_type}, enable_attention_dp=enable_attention_dp, **mapping_kwargs
    )
    cfg = make_pretrained_config(
        # Keep values consistent:
        # hidden_size = num_attention_heads * head_dim.
        num_attention_heads=16,
        head_dim=4,
        num_key_value_heads=num_key_value_heads,
        num_hidden_layers=2,
    )
    model_config = ModelConfig(pretrained_config=cfg, mapping=mapping)

    tokens_per_block = 32
    bindings_cfg = model_config.get_bindings_model_config(tokens_per_block=tokens_per_block)

    # bindings hidden_size is sharded by attn_tp_size and attn_cp_size.
    attn_tp_size = mapping.attn_tp_size if not mapping.enable_attention_dp else 1
    attn_cp_size = mapping.attn_cp_size

    def ceil_div(a, b):
        return (a + b - 1) // b

    assert bindings_cfg.num_heads == ceil_div(cfg.num_attention_heads, attn_tp_size * attn_cp_size)
    # bindings hidden_size is sharded by attn_tp_size.
    assert bindings_cfg.hidden_size == ceil_div(cfg.hidden_size, attn_tp_size)
    if isinstance(cfg.num_key_value_heads, (list, tuple)):
        expected_num_kv_heads_per_layer = [
            ceil_div(kv, attn_tp_size * attn_cp_size) for kv in cfg.num_key_value_heads
        ]
        assert list(bindings_cfg.num_kv_heads_per_layer) == expected_num_kv_heads_per_layer
        assert bindings_cfg.num_kv_heads(0) == expected_num_kv_heads_per_layer[0]
    else:
        assert bindings_cfg.num_kv_heads(0) == ceil_div(
            cfg.num_key_value_heads, attn_tp_size * attn_cp_size
        )

    # tp_size-dependent value (uses mapping.tp_size, not attn_tp_size).
    assert bindings_cfg.mlp_hidden_size == ceil_div(cfg.intermediate_size, mapping.tp_size)
    assert bindings_cfg.tokens_per_block == tokens_per_block


def _make_model_config_with_kv_quant(kv_cache_quant_algo):
    return ModelConfig(quant_config=QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo))


def _make_kv_cache_config(
    *, use_kv_cache_manager_v2: bool, cross_kv_cache_fraction: float | None = None
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        use_kv_cache_manager_v2=use_kv_cache_manager_v2,
        cross_kv_cache_fraction=cross_kv_cache_fraction,
        enable_block_reuse=True,
    )


def test_validate_and_set_kv_cache_quant_auto_uses_checkpoint():
    model_config = _make_model_config_with_kv_quant(QuantAlgo.FP8)
    validate_and_set_kv_cache_quant(model_config, "auto")
    assert model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


@pytest.mark.parametrize(
    "kv_cache_dtype,expected_quant",
    [("fp8", QuantAlgo.FP8), ("fp8_ds_mla", QuantAlgo.FP8), ("nvfp4", QuantAlgo.NVFP4)],
)
def test_validate_and_set_kv_cache_quant_explicit_dtype_overrides(
    kv_cache_dtype: str,
    expected_quant: QuantAlgo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pin a non-SM107 device: on SM107 an explicit NVFP4 request falls back to FP8.
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: 100)
    model_config = _make_model_config_with_kv_quant(QuantAlgo.FP8)
    validate_and_set_kv_cache_quant(model_config, kv_cache_dtype)
    assert model_config.quant_config.kv_cache_quant_algo == expected_quant


@pytest.mark.parametrize("is_encoder_decoder", [False, True])
def test_validate_and_set_kv_cache_quant_rejects_invalid_dtype(is_encoder_decoder):
    model_config = _make_model_config_with_kv_quant(QuantAlgo.FP8)
    model_config.is_encoder_decoder = is_encoder_decoder
    with pytest.raises(ValueError, match="Accepted types are"):
        validate_and_set_kv_cache_quant(model_config, "invalid_dtype")


@pytest.mark.parametrize(
    "kv_cache_dtype,checkpoint_quant,expected_quant",
    [
        ("fp8", None, QuantAlgo.FP8),
        ("fp8_ds_mla", None, QuantAlgo.FP8),
        ("nvfp4", None, QuantAlgo.NVFP4),
        ("fp8", QuantAlgo.NVFP4, QuantAlgo.FP8),
        ("auto", QuantAlgo.FP8, QuantAlgo.FP8),
        ("auto", QuantAlgo.NVFP4, QuantAlgo.NVFP4),
    ],
)
@pytest.mark.parametrize("sm107", [False, True])
def test_validate_and_set_kv_cache_quant_preserves_encoder_decoder_self_cache(
    kv_cache_dtype: str,
    checkpoint_quant: QuantAlgo | None,
    expected_quant: QuantAlgo,
    sm107: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sm107:
        _mock_sm107(monkeypatch)
    else:
        monkeypatch.setattr(
            "tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: 100
        )
    model_config = ModelConfig(
        is_encoder_decoder=True,
        quant_config=QuantConfig(kv_cache_quant_algo=checkpoint_quant),
    )

    validate_and_set_kv_cache_quant(model_config, kv_cache_dtype)

    if sm107 and expected_quant == QuantAlgo.NVFP4:
        expected_quant = QuantAlgo.FP8
    assert model_config.quant_config.kv_cache_quant_algo == expected_quant


@pytest.mark.parametrize("model_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_encoder_decoder", [False, True])
@pytest.mark.parametrize(
    "weight_quant,checkpoint_quant",
    [(None, None), (QuantAlgo.FP8, None), (None, QuantAlgo.INT8)],
)
def test_validate_and_set_kv_cache_quant_preserves_unaffected_configs(
    model_dtype: torch.dtype,
    is_encoder_decoder: bool,
    weight_quant: QuantAlgo | None,
    checkpoint_quant: QuantAlgo | None,
) -> None:
    pretrained_config = make_pretrained_config(head_dim=4, is_encoder_decoder=is_encoder_decoder)
    pretrained_config.torch_dtype = model_dtype
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        quant_config=QuantConfig(quant_algo=weight_quant, kv_cache_quant_algo=checkpoint_quant),
    )

    validate_and_set_kv_cache_quant(model_config, "auto")

    assert model_config.quant_config.kv_cache_quant_algo == checkpoint_quant
    assert model_config.quant_config.quant_algo == weight_quant
    assert model_config.torch_dtype == model_dtype


def _mock_sm107(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: 107)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.model_loader.torch.cuda.is_available",
        lambda: True,
    )


def test_validate_and_set_kv_cache_quant_downgrades_nvfp4_on_sm107(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sm107(monkeypatch)
    model_config = _make_model_config_with_kv_quant(QuantAlgo.FP8)
    validate_and_set_kv_cache_quant(model_config, "nvfp4")
    assert model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


@pytest.mark.parametrize("requested_dtype", ["nvfp4", "auto"])
def test_validate_and_set_kv_cache_quant_keeps_dsa_nvfp4_on_sm107(
    monkeypatch: pytest.MonkeyPatch,
    requested_dtype: str,
) -> None:
    """DSA attends over FP8 rows gathered from its NVFP4 latent cache, or reads its records
    with PrimTS, so the cache stays NVFP4 on SM107."""
    _mock_sm107(monkeypatch)
    kv_cache_quant_algo = QuantAlgo.NVFP4 if requested_dtype == "auto" else QuantAlgo.FP8
    model_config = _make_model_config_with_kv_quant(kv_cache_quant_algo)
    model_config.sparse_attention_config = DeepSeekSparseAttentionConfig()
    model_config.quant_config_dict = {
        "model.layers.0.attention": QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)
    }
    validate_and_set_kv_cache_quant(model_config, requested_dtype)
    assert model_config.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
    for layer_quant_config in model_config.quant_config_dict.values():
        assert layer_quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4


def _make_mixed_precision_model_config():
    """MIXED_PRECISION checkpoint shape: global config plus per-layer entries
    whose kv_cache_quant_algo comes only from hf_quant_config.json (None here)."""
    return ModelConfig(
        quant_config=QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=None),
        quant_config_dict={
            "model.layers.0.attention": QuantConfig(quant_algo=QuantAlgo.FP8),
            "model.layers.0.mixer.experts": QuantConfig(quant_algo=QuantAlgo.NVFP4),
        },
    )


def test_validate_and_set_kv_cache_quant_propagates_to_quant_config_dict():
    """Explicit kv_cache_config.dtype must override the per-layer QuantConfigs
    too, otherwise the KV pool (sized from the global config) and attention
    modules (built from per-layer configs) disagree on KV element size."""
    model_config = _make_mixed_precision_model_config()
    validate_and_set_kv_cache_quant(model_config, "fp8")
    assert model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    for layer_quant_config in model_config.quant_config_dict.values():
        assert layer_quant_config.kv_cache_quant_algo == QuantAlgo.FP8


def test_validate_and_set_kv_cache_quant_auto_keeps_quant_config_dict():
    model_config = _make_mixed_precision_model_config()
    validate_and_set_kv_cache_quant(model_config, "auto")
    for layer_quant_config in model_config.quant_config_dict.values():
        assert layer_quant_config.kv_cache_quant_algo is None


@pytest.mark.parametrize("target_support", [None, False, True])
@pytest.mark.parametrize("requested_dtype", ["nvfp4", "auto"])
def test_validate_and_set_kv_cache_quant_respects_selected_target(
    monkeypatch: pytest.MonkeyPatch, target_support: bool | None, requested_dtype: str
) -> None:
    _mock_sm107(monkeypatch)
    model_config = _make_mixed_precision_model_config()
    if target_support is not None:
        model_config.modeling_v2_target = type(
            "Target", (), {"supports_nvfp4_kv_cache": target_support}
        )
    if requested_dtype == "auto":
        model_config.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
        for quant in model_config.quant_config_dict.values():
            quant.kv_cache_quant_algo = QuantAlgo.NVFP4
    validate_and_set_kv_cache_quant(model_config, requested_dtype)
    expected = QuantAlgo.NVFP4 if target_support else QuantAlgo.FP8
    assert model_config.quant_config.kv_cache_quant_algo == expected
    assert all(
        quant.kv_cache_quant_algo == expected for quant in model_config.quant_config_dict.values()
    )


@pytest.mark.parametrize("implementation", [None, "triton", "msa"])
@pytest.mark.parametrize("requested_dtype", ["nvfp4", "auto"])
def test_validate_and_set_kv_cache_quant_sm107_downgrade_propagates_to_quant_config_dict(
    monkeypatch: pytest.MonkeyPatch,
    implementation: str | None,
    requested_dtype: str,
) -> None:
    """The SM107 NVFP4->FP8 decision must reach per-layer QuantConfigs too,
    otherwise a mixed-precision checkpoint and the KV pool (sized from the
    global config) disagree. MiniMax-M3 MSA keeps NVFP4, which its hybrid
    cache serves on SM107; every other configuration falls back to FP8."""
    _mock_sm107(monkeypatch)
    model_config = _make_mixed_precision_model_config()
    if implementation is not None:
        model_config.sparse_attention_config = MiniMaxM3SparseAttentionConfig(
            implementation=implementation
        )
    if requested_dtype == "auto":
        model_config.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
        for layer_quant_config in model_config.quant_config_dict.values():
            layer_quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
    validate_and_set_kv_cache_quant(model_config, requested_dtype)
    expected = QuantAlgo.NVFP4 if implementation == "msa" else QuantAlgo.FP8
    assert model_config.quant_config.kv_cache_quant_algo == expected
    for layer_quant_config in model_config.quant_config_dict.values():
        assert layer_quant_config.kv_cache_quant_algo == expected


def _write_routed_expert_blocks(
    checkpoint_dir: Path, block_dtypes: dict[str, str], shape: list[int] | None = None
) -> None:
    """Write one shard per block holding its first routed expert weight, plus the index."""
    weight_map = {}
    for shard_idx, (block, dtype) in enumerate(block_dtypes.items()):
        shard_name = f"model-{shard_idx + 1:05d}-of-{len(block_dtypes):05d}.safetensors"
        tensor_name = _DEEPSEEK_V4_BLOCK_ROUTED_EXPERT_WEIGHT_TEMPLATE.format(block=block)
        entry = {"dtype": dtype, "shape": shape or [3072, 3584], "data_offsets": [0, 0]}
        header = json.dumps({tensor_name: entry}).encode("utf-8")
        with open(checkpoint_dir / shard_name, "wb") as f:
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
        weight_map[tensor_name] = shard_name
    with open(checkpoint_dir / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": weight_map}, f)


def _write_safetensors_header(checkpoint_dir, tensor_dtype, tensor_shape):
    _write_routed_expert_blocks(checkpoint_dir, {"layers.0": tensor_dtype}, tensor_shape)


@pytest.mark.parametrize(
    "tensor_dtype,tensor_shape,expected_layout,expected_is_base",
    [
        pytest.param("I8", [2048, 2048], "mxfp4", False, id="mxfp4"),
        pytest.param("U8", [2048, 2048], "nvfp4", False, id="nvfp4"),
        pytest.param("F8_E4M3", [2048, 4096], None, True, id="base-fp8"),
    ],
)
def test_deepseek_v4_base_checkpoint_detection(
    tmp_path, tensor_dtype, tensor_shape, expected_layout, expected_is_base
):
    _write_safetensors_header(tmp_path, tensor_dtype, tensor_shape)

    assert ModelConfig._detect_deepseek_v4_routed_moe_layout(str(tmp_path)) == expected_layout
    assert ModelConfig._is_deepseek_v4_base_checkpoint(str(tmp_path)) is expected_is_base


def test_nvfp4_plus_override_selects_only_the_cutedsl_moe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under the override AUTO resolves to CUTEDSL, while another explicit backend
    and a checkpoint that names NVFP4_PLUS are rejected as the config loads.

    The config pre-pass in load_config_and_apply_defaults reads the checkpoint
    without the requested backend, so AUTO must pass get_mxfp4_quant_algo.
    """
    monkeypatch.setenv("OVERRIDE_QUANT_ALGO", "NVFP4_PLUS")
    assert ModelConfig.resolve_moe_backend("AUTO", "DeepseekV4ForCausalLM") == "CUTEDSL"
    assert ModelConfig.get_mxfp4_quant_algo("AUTO") == QuantAlgo.NVFP4_PLUS
    with pytest.raises(ValueError, match="moe_config.backend: CUTEDSL"):
        ModelConfig.get_mxfp4_quant_algo("TRTLLM")
    with pytest.raises(ValueError, match="OVERRIDE_QUANT_ALGO=NVFP4_PLUS"):
        read_modelopt_quant_config({"quantization": {"quant_algo": "NVFP4_PLUS"}})


@pytest.mark.parametrize(
    "tactic, names_the_override",
    [("nvfp4_plus", True), ("trtllm.cutlass.grouped_gemm.nvfp4", False)],
    ids=["nvfp4_plus_without_override", "nvfp4"],
)
def test_an_mxfp4_checkpoint_refuses_a_tactic_naming_none_of_its_run_formats(
    monkeypatch: pytest.MonkeyPatch, tactic: str, names_the_override: bool
) -> None:
    """MXFP4 experts run as one of three formats, so a tactic naming none of them fails as the
    checkpoint is read, and an NVFP4_PLUS one is told the override that selects its format."""
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    with pytest.raises(ValueError, match="names no implementation of a format MXFP4") as error:
        ModelConfig.get_mxfp4_quant_algo("AUTO", moe_tactic=tactic)
    assert ("OVERRIDE_QUANT_ALGO=NVFP4_PLUS" in str(error.value)) is names_the_override


def test_deepseek_v4_mxfp4_experts_take_the_nvfp4_plus_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MXFP4 checkpoint's routed experts become NVFP4_PLUS with 32-value blocks."""
    monkeypatch.setenv("OVERRIDE_QUANT_ALGO", "NVFP4_PLUS")
    _write_safetensors_header(tmp_path, "I8", [2048, 2048])
    layer_quant_config = ModelConfig._set_deepseek_v4_routed_moe_quant_config(
        types.SimpleNamespace(num_hidden_layers=2),
        str(tmp_path),
        MoESelection(backend="CUTEDSL").request(),
        None,
    )
    for layer_idx in range(2):
        experts = layer_quant_config[f"model.layers.{layer_idx}.mlp.experts"]
        assert experts.quant_algo == QuantAlgo.NVFP4_PLUS
        assert experts.group_size == 32


def _mtp_one_model_spec_config(
    num_nextn_predict_layers: int, **moe_selection: str
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        spec_dec_mode=types.SimpleNamespace(is_mtp_one_model=lambda: True),
        num_nextn_predict_layers=num_nextn_predict_layers,
        **moe_selection,
    )


_NVFP4_LAYOUT, _MXFP4_LAYOUT = (QuantAlgo.NVFP4, 16), (QuantAlgo.W4A8_MXFP4_MXFP8, 32)


@pytest.mark.parametrize(
    "num_hidden_layers, mtp_blocks, num_nextn_predict_layers, expected_mtp",
    [
        # An NVFP4 checkpoint whose MTP block stores MXFP4 experts: the MTP layers (as many as
        # the speculative config runs) take the block's format, the others NVFP4.
        (3, {"mtp.0": "I8"}, 3, [_MXFP4_LAYOUT] * 3),
        # Two blocks of different formats: MTP layer j is configured from block mtp.{j}.
        (3, {"mtp.0": "I8", "mtp.1": "U8"}, 2, [_MXFP4_LAYOUT, _NVFP4_LAYOUT]),
        # No MTP block in the checkpoint: the MTP layer takes the layers.0 format.
        (2, {}, 1, [_NVFP4_LAYOUT]),
    ],
    ids=["one_block_three_layers", "two_blocks", "no_block"],
)
def test_deepseek_v4_mtp_layers_take_the_routed_moe_layout_of_their_mtp_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    num_hidden_layers: int,
    mtp_blocks: dict[str, str],
    num_nextn_predict_layers: int,
    expected_mtp: list[tuple[QuantAlgo, int]],
) -> None:
    """Regression: the MXFP4 MTP block of an NVFP4 DeepSeek-V4 export was loaded as NVFP4."""
    from tensorrt_llm._torch import model_config as model_config_module

    monkeypatch.setattr(model_config_module, "get_sm_version", lambda: 100)
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    _write_routed_expert_blocks(
        tmp_path, {**{f"layers.{i}": "U8" for i in range(num_hidden_layers)}, **mtp_blocks}
    )

    layer_quant_config = ModelConfig._set_deepseek_v4_routed_moe_quant_config(
        types.SimpleNamespace(
            num_hidden_layers=num_hidden_layers, num_nextn_predict_layers=max(len(mtp_blocks), 1)
        ),
        str(tmp_path),
        MoESelection(backend="MEGAMOE_CUTEDSL").request(),
        None,
        _mtp_one_model_spec_config(num_nextn_predict_layers),
    )

    expected = [_NVFP4_LAYOUT] * num_hidden_layers + expected_mtp
    assert sorted(layer_quant_config) == sorted(
        f"model.layers.{i}.mlp.experts" for i in range(len(expected))
    )
    for layer_idx, layout in enumerate(expected):
        experts = layer_quant_config[f"model.layers.{layer_idx}.mlp.experts"]
        assert (experts.quant_algo, experts.group_size) == layout, layer_idx


# The inline quantization config of DeepSeek-V4-Flash.
_DEEPSEEK_V4_INLINE_FP8 = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}


@pytest.mark.parametrize(
    "quantization_config, expert_dtype, expected",
    [
        pytest.param(_DEEPSEEK_V4_INLINE_FP8, "fp4", "mxfp4", id="fp8-fp4-experts"),
        pytest.param(_DEEPSEEK_V4_INLINE_FP8, "fp8", None, id="fp8-fp8-experts"),
        pytest.param(_DEEPSEEK_V4_INLINE_FP8, None, None, id="fp8-no-expert-dtype"),
        pytest.param(
            {**_DEEPSEEK_V4_INLINE_FP8, "producer": {"name": "modelopt"}},
            "fp4",
            None,
            id="modelopt",
        ),
    ],
)
def test_deepseek_v4_config_json_declares_mxfp4_experts_only_in_deepseeks_fp8_format(
    quantization_config: dict, expert_dtype: str | None, expected: str | None
) -> None:
    pretrained_config = types.SimpleNamespace()
    if expert_dtype is not None:
        pretrained_config.expert_dtype = expert_dtype

    assert (
        ModelConfig._declared_deepseek_v4_routed_moe_layout(pretrained_config, quantization_config)
        == expected
    )


@pytest.mark.parametrize(
    "first_expert_dtype, declared_layout, expected",
    [
        pytest.param(None, "mxfp4", (QuantAlgo.W4A16_MXFP4, 32), id="no-shard-declared-mxfp4"),
        pytest.param(None, None, None, id="no-shard-nothing-declared"),
        # A shard header decides, also against the declared format.
        pytest.param("F8_E4M3", "mxfp4", None, id="fp8-header-declared-mxfp4"),
        pytest.param("I8", None, (QuantAlgo.W4A16_MXFP4, 32), id="mxfp4-header"),
    ],
)
def test_deepseek_v4_declared_routed_moe_layout_applies_only_without_a_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_expert_dtype: str | None,
    declared_layout: str | None,
    expected: tuple[QuantAlgo, int] | None,
) -> None:
    """A checkpoint directory without weight shards, as on a ModelExpress receiver, takes
    the declared routed-expert format; a shard header overrides it."""
    from tensorrt_llm._torch import model_config as model_config_module

    monkeypatch.setattr(model_config_module, "get_sm_version", lambda: 90)
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    _write_routed_expert_blocks(tmp_path, {"layers.0": first_expert_dtype or "I8"}, [2048, 2048])
    if first_expert_dtype is None:
        # The index still names the shard.
        for shard in tmp_path.glob("*.safetensors"):
            shard.unlink()

    layer_quant_config = ModelConfig._set_deepseek_v4_routed_moe_quant_config(
        types.SimpleNamespace(num_hidden_layers=2),
        str(tmp_path),
        moe_impl_request("CUTLASS"),
        None,
        declared_layout=declared_layout,
    )

    if expected is None:
        assert layer_quant_config is None
    else:
        assert sorted(layer_quant_config) == [f"model.layers.{i}.mlp.experts" for i in range(2)]
        for experts in layer_quant_config.values():
            assert (experts.quant_algo, experts.group_size) == expected


_DEEPSEEK_V4_MIXED_PRECISION_FILE = {
    "producer": {"name": "modelopt"},
    "quantization": {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            "layers.0.ffn.experts.0.w1": {"quant_algo": "NVFP4", "group_size": 16}
        },
    },
}


@pytest.mark.parametrize(
    "quantization_config, hf_quant_config, expert_dtype, expected",
    [
        pytest.param(
            _DEEPSEEK_V4_INLINE_FP8,
            None,
            "fp4",
            {(QuantAlgo.W4A16_MXFP4, 32)},
            id="fp8-fp4-experts",
        ),
        pytest.param(_DEEPSEEK_V4_INLINE_FP8, None, "fp8", None, id="fp8-fp8-experts"),
        pytest.param(_DEEPSEEK_V4_INLINE_FP8, None, None, None, id="fp8-no-expert-dtype"),
        pytest.param(
            _DEEPSEEK_V4_INLINE_FP8,
            _DEEPSEEK_V4_MIXED_PRECISION_FILE,
            "fp4",
            {(QuantAlgo.NVFP4, 16)},
            id="modelopt-mixed-precision-file",
        ),
        pytest.param(
            {"producer": {"name": "modelopt"}, "quant_algo": "FP8_BLOCK_SCALES"},
            None,
            "fp4",
            None,
            id="inline-modelopt",
        ),
    ],
)
def test_deepseek_v4_checkpoint_without_shards_takes_the_expert_format_of_its_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quantization_config: dict,
    hf_quant_config: dict | None,
    expert_dtype: str | None,
    expected: set[tuple[QuantAlgo, int]] | None,
) -> None:
    """A checkpoint directory with only its metadata, as on a ModelExpress receiver, builds
    MXFP4 experts only when DeepSeek's own FP8 config declares `expert_dtype: fp4`."""
    from tensorrt_llm._torch import model_config as model_config_module
    from tensorrt_llm._torch.configs.deepseekv4 import DeepseekV4Config

    monkeypatch.setattr(model_config_module, "get_sm_version", lambda: 90)
    monkeypatch.setattr(model_config_module, "is_sm_100f", lambda sm_version=None: False)
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    fields = {} if expert_dtype is None else {"expert_dtype": expert_dtype}
    pretrained_config = DeepseekV4Config(
        architectures=["DeepseekV4ForCausalLM"],
        num_hidden_layers=2,
        compress_ratios=[0, 4],
        quantization_config=deepcopy(quantization_config),
        **fields,
    )
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained_config
    )
    if hf_quant_config is not None:
        (tmp_path / "hf_quant_config.json").write_text(json.dumps(hf_quant_config))
    _write_routed_expert_blocks(tmp_path, {"layers.0": "I8"})
    for shard in tmp_path.glob("*.safetensors"):
        shard.unlink()

    model_config = ModelConfig.from_pretrained(str(tmp_path))

    assert model_config.moe_backend == "CUTLASS"
    layer_quant_config = model_config.quant_config_dict
    if expected is None:
        assert layer_quant_config is None
    else:
        assert {
            (config.quant_algo, config.group_size) for config in layer_quant_config.values()
        } == (expected)


@pytest.mark.parametrize("sidecar", [True, False], ids=["modelopt-file", "modelopt-inline"])
def test_deepseek_v41_nvfp4_checkpoint_quantization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: bool
) -> None:
    """Resolve dense FP8 separately from the checkpoint's NVFP4 expert policy."""
    from tensorrt_llm._torch import model_config as model_config_module
    from tensorrt_llm._torch.configs.deepseek_v41 import DeepseekV41Config

    quantization = {
        "quant_algo": "MIXED_PRECISION",
        "group_size": 16,
        "kv_cache_quant_algo": "FP8",
        "exclude_modules": ["*.attn.*", "*.ffn.shared_experts.*", "head", "mtp.*"],
        "quantized_layers": {
            "layers.0.ffn.experts": {"quant_algo": "NVFP4", "group_size": 16},
            "model.layers.0.self_attn.o_proj": {
                "quant_algo": "FP8_BLOCK_SCALES",
                "group_size": 128,
            },
        },
    }
    inline = {
        **deepcopy(quantization),
        "producer": {"name": "modelopt"},
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
        "modules_to_not_convert": ["*engram*"],
    }
    pretrained = DeepseekV41Config(
        architectures=["DeepseekV41ForCausalLM"], quantization_config=deepcopy(inline)
    )
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained
    )
    _write_safetensors_header(tmp_path, "U8", [2304, 2560])
    if sidecar:
        # The file's explicit null must win over the inline KV policy.
        quantization["kv_cache_quant_algo"] = None
        (tmp_path / "hf_quant_config.json").write_text(
            json.dumps({"producer": inline["producer"], "quantization": quantization})
        )

    model_config = ModelConfig.from_pretrained(str(tmp_path), moe_backend="CUTLASS")
    dense = model_config.quant_config
    assert dense.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert dense.group_size == 128
    assert dense.kv_cache_quant_algo == (None if sidecar else QuantAlgo.FP8)
    assert dense.is_module_excluded_from_quantization("model.layers.1.engram.kv_proj")
    assert not dense.is_module_excluded_from_quantization("model.layers.0.mlp.shared_experts")
    for layer in range(pretrained.num_hidden_layers):
        expert = model_config.quant_config_dict[f"model.layers.{layer}.mlp.experts"]
        assert expert.quant_algo == QuantAlgo.NVFP4
        assert expert.group_size == 16
    explicit = model_config.quant_config_dict["model.layers.0.self_attn.o_proj"]
    assert explicit.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert explicit.group_size == 128
    assert explicit.kv_cache_quant_algo == dense.kv_cache_quant_algo
    assert pretrained.quantization_config == inline


def test_deepseek_v4_missing_compress_ratios_raises(tmp_path, monkeypatch):
    """DeepSeek-V4 load must fail fast with a clear error when neither the
    checkpoint config nor a user ``sparse_attention_config`` provides
    ``compress_ratios``.

    Regression test: previously ``compress_ratios`` could stay ``None`` and the
    internal normalization comprehension raised an opaque
    ``TypeError: 'NoneType' object is not iterable`` mid-load.
    """
    from tensorrt_llm._torch import model_config as model_config_module
    from tensorrt_llm._torch.configs.deepseekv4 import DeepseekV4Config

    pretrained_config = DeepseekV4Config(
        architectures=["DeepseekV4ForCausalLM"],
        compress_ratios=None,
        num_hidden_layers=4,
    )

    # Avoid touching the filesystem for the HF config load; the empty tmp_path
    # makes the real ``_is_deepseek_v4_base_checkpoint`` probe return False.
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained_config
    )

    with pytest.raises(ValueError, match="compress_ratios"):
        ModelConfig.from_pretrained(str(tmp_path))


_TRTLLM_FP8_BLOCK_EXCLUDES = ["*kv_b_proj*", "*k_b_proj*", "*eh_proj"]


def _load_with_tactic(
    tmp_path, monkeypatch, tactic, quant_algo, architecture="DummyMoeForCausalLM"
):
    """``from_pretrained`` on a modelopt checkpoint of one global ``quant_algo``."""
    from transformers import PretrainedConfig

    from tensorrt_llm._torch import model_config as model_config_module

    pretrained = PretrainedConfig(architectures=[architecture])
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained
    )
    monkeypatch.setattr(model_config_module, "is_sm_100f", lambda: False)
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": quant_algo}})
    )
    return ModelConfig.from_pretrained(str(tmp_path), moe_tactic=tactic)


@pytest.mark.parametrize(
    "tactic, backend, exclude_modules",
    [
        pytest.param(None, "CUTLASS", None, id="no_tactic"),
        pytest.param("trtllm_gen", "TRTLLM", _TRTLLM_FP8_BLOCK_EXCLUDES, id="one_family"),
        pytest.param("deepgemm.cuda.grouped_gemm.fp8_block_scales", "DEEPGEMM", None, id="full_id"),
        # TRTLLM-gen and Marlin leaves; the FP8 block-scales format leaves one.
        pytest.param("fused_moe", "TRTLLM", _TRTLLM_FP8_BLOCK_EXCLUDES, id="narrowed_family"),
    ],
)
def test_a_tactic_sets_the_backend_the_checkpoint_is_read_for(
    tmp_path, monkeypatch, tactic, backend, exclude_modules
):
    """Quant parsing and the final literal follow the family a pin settles on.

    The FP8 block-scales exclusions are what parsing adds for TRTLLM, so they
    show which family parsing saw. The architecture-only hint is CUTLASS on a
    non-SM100 machine, so it must not decide for a pin. Without a tactic both
    are AUTO, which resolves to CUTLASS there.
    """
    model_config = _load_with_tactic(tmp_path, monkeypatch, tactic, "FP8_BLOCK_SCALES")

    assert model_config.moe_backend == backend
    assert model_config.moe_backend_requested == "AUTO"
    assert model_config.moe_tactic == tactic
    assert model_config.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert model_config.quant_config.exclude_modules == exclude_modules


def test_a_tactic_is_narrowed_to_the_checkpoints_format(tmp_path, monkeypatch):
    """``mega_moe`` names a CuteDSL NVFP4 and a DeepGEMM MXFP4 leaf; NVFP4 settles it."""
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import backend_family_of

    model_config = _load_with_tactic(tmp_path, monkeypatch, "mega_moe", "NVFP4")

    assert model_config.moe_backend == backend_family_of(TrtllmCutedslMegaMoeNvfp4Impl)


def test_a_tactic_spanning_families_for_the_checkpoint_fails_at_load(tmp_path, monkeypatch):
    """Model code is built for one family, so a tactic still naming several is refused."""
    with pytest.raises(ValueError, match="several backend families"):
        _load_with_tactic(tmp_path, monkeypatch, "fp8_block_scales", "FP8_BLOCK_SCALES")


def _load_deepseek_v41_with_an_mxfp4_mtp_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs
) -> tuple[ModelConfig, QuantConfig]:
    """Load, on SM100, an NVFP4 DeepSeek-V4.1 checkpoint whose MTP block stores MXFP4 experts, with
    one MTP layer; return the config and the quant config of the MTP layer's experts."""
    from tensorrt_llm._torch import model_config as model_config_module
    from tensorrt_llm._torch.configs.deepseek_v41 import DeepseekV41Config

    monkeypatch.setattr(model_config_module, "get_sm_version", lambda: 100)
    inline = {
        "producer": {"name": "modelopt"},
        "quant_algo": "MIXED_PRECISION",
        "group_size": 16,
        "exclude_modules": ["*.attn.*", "*.ffn.shared_experts.*", "head", "mtp.*"],
        "quantized_layers": {"layers.0.ffn.experts": {"quant_algo": "NVFP4", "group_size": 16}},
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    pretrained = DeepseekV41Config(
        architectures=["DeepseekV41ForCausalLM"], quantization_config=deepcopy(inline)
    )
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained
    )
    _write_routed_expert_blocks(tmp_path, {"layers.0": "U8", "mtp.0": "I8"}, [2304, 2560])

    kwargs.setdefault("spec_config", _mtp_one_model_spec_config(1))
    model_config = ModelConfig.from_pretrained(str(tmp_path), **kwargs)
    experts = model_config.quant_config_dict
    assert experts["model.layers.0.mlp.experts"].quant_algo == QuantAlgo.NVFP4
    return model_config, experts[f"model.layers.{pretrained.num_hidden_layers}.mlp.experts"]


@pytest.mark.parametrize("tactic", ["mega_moe", "trtllm.mega_moe"])
def test_a_tactic_settles_the_target_backend_without_its_mtp_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tactic: str
) -> None:
    """Regression: a target's moe_config.tactic reached the MTP block's experts, so loading raised.

    ``trtllm.mega_moe`` names no MXFP4 format for the MTP block; ``mega_moe`` spans two backend
    families once the MTP layers count. The MTP layers select their own implementations (AUTO).
    """
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import backend_family_of, mxfp4_quant_algo

    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    model_config, mtp = _load_deepseek_v41_with_an_mxfp4_mtp_block(
        tmp_path, monkeypatch, moe_tactic=tactic
    )

    assert model_config.moe_backend == backend_family_of(TrtllmCutedslMegaMoeNvfp4Impl)
    assert (mtp.quant_algo, mtp.group_size) == (mxfp4_quant_algo(None, 100), 32)


def test_the_mtp_block_takes_the_format_of_a_speculative_tactic_next_to_a_target_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: with a target selecting by moe_config.backend, the MTP block's MXFP4 format
    followed that backend while its layers run ``speculative_config.moe_tactic``."""
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    model_config, mtp = _load_deepseek_v41_with_an_mxfp4_mtp_block(
        tmp_path,
        monkeypatch,
        moe_backend="CUTLASS",
        spec_config=_mtp_one_model_spec_config(1, moe_tactic="cutlass.w4a8_mxfp4_fp8"),
    )

    assert model_config.moe_backend == "CUTLASS"
    assert (mtp.quant_algo, mtp.group_size) == (QuantAlgo.W4A8_MXFP4_FP8, 32)


@pytest.mark.parametrize(
    "target, spec_selection, per_layer_dynamic, error",
    [
        # AUTO MTP layers next to a pinned target run MEGAMOE_CUTEDSL under per-layer dynamic
        # EPLB, and plain AUTO without it. The error names the setting that chose the backend.
        (
            {"moe_tactic": "trtllm.mega_moe"},
            {},
            True,
            "but speculative_config.moe_backend is AUTO, which moe_config.load_balancer "
            "(per-layer dynamic EPLB) resolves to MEGAMOE_CUTEDSL.",
        ),
        ({"moe_tactic": "trtllm.mega_moe"}, {}, False, None),
        # MTP layers pinned next to a target selecting by backend run their own tactic.
        (
            {"moe_backend": "CUTEDSL"},
            {"moe_tactic": "cutlass.w4a8_mxfp4_fp8"},
            False,
            "but the speculative_config.moe_tactic *.cutlass.*.w4a8_mxfp4_fp8 names no NVFP4_PLUS",
        ),
    ],
    ids=["auto_under_per_layer_dynamic", "auto", "speculative_tactic"],
)
def test_the_mtp_block_checks_nvfp4_plus_against_the_mtp_layers_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: dict[str, str],
    spec_selection: dict[str, str],
    per_layer_dynamic: bool,
    error: str | None,
) -> None:
    """Regression: the MTP block's MXFP4 format was checked against a selection other than the one
    its layers are built with, so OVERRIDE_QUANT_ALGO=NVFP4_PLUS failed only once they were built."""
    from tensorrt_llm.llmapi.llm_args import MoePerLayerDynamicLoadBalancerConfig

    monkeypatch.setenv("OVERRIDE_QUANT_ALGO", "NVFP4_PLUS")
    load = functools.partial(
        _load_deepseek_v41_with_an_mxfp4_mtp_block,
        tmp_path,
        monkeypatch,
        spec_config=_mtp_one_model_spec_config(1, **spec_selection),
        moe_load_balancer=(
            MoePerLayerDynamicLoadBalancerConfig(num_slots=72) if per_layer_dynamic else None
        ),
        **target,
    )
    if error is not None:
        with pytest.raises(ValueError, match="OVERRIDE_QUANT_ALGO=NVFP4_PLUS") as raised:
            load()
        assert error in str(raised.value)
        return
    _, mtp = load()
    assert (mtp.quant_algo, mtp.group_size) == (QuantAlgo.NVFP4_PLUS, 32)


_FP8_BLOCK = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)
_MXFP4 = QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8)
_NVFP4 = QuantConfig(quant_algo=QuantAlgo.NVFP4)
_MIXED = QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION)


@pytest.mark.parametrize(
    "tactic, quant_config, quant_config_dict, backend",
    [
        # DeepSeek-V4 MXFP4: FP8 block-scale attention, MXFP4 routed experts.
        pytest.param(
            "deepgemm",
            _FP8_BLOCK,
            {"model.layers.0.self_attn.wq_a": _FP8_BLOCK, "model.layers.0.mlp.experts": _MXFP4},
            "MEGAMOE_DEEPGEMM",
            id="experts_entry",
        ),
        # Per-linear expert keys describe the experts module they sit under.
        pytest.param(
            "mega_moe",
            _MIXED,
            {
                "model.layers.0.self_attn.q_proj": _MXFP4,
                "model.layers.0.block_sparse_moe.experts.0.w1": _NVFP4,
                "model.layers.0.block_sparse_moe.experts.0.w2": _NVFP4,
            },
            "MEGAMOE_CUTEDSL",
            id="per_expert_keys",
        ),
        # No experts entry: the experts run as the global format.
        pytest.param(
            "mega_moe",
            _NVFP4,
            {"model.layers.0.self_attn.q_proj": _MXFP4},
            "MEGAMOE_CUTEDSL",
            id="global_format",
        ),
    ],
)
def test_a_tactic_is_narrowed_by_the_expert_formats_only(
    tactic, quant_config, quant_config_dict, backend
):
    """Formats of other modules do not keep a tactic spanning families."""
    assert (
        ModelConfig.pinned_moe_backend(tactic, quant_config, quant_config_dict, architecture="")
        == backend
    )


def test_a_tactic_spanning_families_across_moe_layers_fails():
    """Experts of two formats leave ``mega_moe`` one family per layer, not one per model."""
    quant_config_dict = {
        "model.layers.0.mlp.experts": _NVFP4,
        "model.layers.1.mlp.experts": _MXFP4,
    }
    with pytest.raises(ValueError, match="several backend families"):
        ModelConfig.pinned_moe_backend("mega_moe", _MIXED, quant_config_dict, architecture="")


_KIMI_K3 = "KimiK3ForConditionalGeneration"
# How the compressed-tensors parser reads the original moonshotai/Kimi-K3.
_K3_CHECKPOINT = QuantConfig(quant_algo=QuantAlgo.W4A16_MXFP4, group_size=32)


@pytest.mark.parametrize(
    "quant_config_dict, backend",
    [
        pytest.param(None, "MEGAMOE_DEEPGEMM", id="default_format"),
        pytest.param(
            {"model.layers.1.block_sparse_moe.experts": _NVFP4},
            "MEGAMOE_CUTEDSL",
            id="per_layer_entries",
        ),
    ],
)
def test_a_tactic_on_kimi_k3_follows_the_format_its_experts_run_as(quant_config_dict, backend):
    """Kimi K3 runs its routed experts as W4A8_MXFP4_MXFP8 unless the checkpoint lists them."""
    assert (
        ModelConfig.pinned_moe_backend(
            "mega_moe", _K3_CHECKPOINT, quant_config_dict, architecture=_KIMI_K3
        )
        == backend
    )


@pytest.mark.parametrize(
    "quant_config, architecture",
    [
        pytest.param(QuantConfig(), "LlamaForCausalLM", id="dense"),
        pytest.param(_K3_CHECKPOINT, "Qwen3MoeForCausalLM", id="unserved_format"),
    ],
)
def test_a_tactic_serving_no_expert_format_builds_for_auto(monkeypatch, quant_config, architecture):
    """No family follows from ``mega_moe`` there; ``resolve_moe_impl`` refuses its MoE layers."""
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    warnings = []
    monkeypatch.setattr(logger, "warning_once", lambda message, key: warnings.append(message))

    backend = ModelConfig.pinned_moe_backend(
        "mega_moe", quant_config, None, architecture=architecture
    )

    assert backend == ModelConfig.resolve_moe_backend("AUTO", architecture, quant_config)
    assert len(warnings) == 1
    assert repr(moe_impl_request(tactic="mega_moe").label) in warnings[0]
    assert f"moe_backend {backend}" in warnings[0]


@pytest.mark.parametrize(
    "tactic, quant_algo, backend",
    [
        (None, QuantAlgo.W4A8_MXFP4_MXFP8, "TRTLLM"),
        ("trtllm.trtllm_gen.fused_moe.w4a16_mxfp4", QuantAlgo.W4A16_MXFP4, "TRTLLM"),
        # No quant segment: the one MXFP4 format among its matches is the format.
        ("deepgemm.mega_moe", QuantAlgo.W4A8_MXFP4_MXFP8, "MEGAMOE_DEEPGEMM"),
    ],
    ids=["no_tactic", "w4a16", "no_quant_segment"],
)
def test_an_mxfp4_checkpoint_runs_as_the_format_the_tactic_names(
    tmp_path, monkeypatch, tactic, quant_algo, backend
):
    """MXFP4 weights run as several formats; the implementations requested pick one."""
    from transformers import PretrainedConfig

    from tensorrt_llm._torch import model_config as model_config_module

    pretrained = PretrainedConfig(
        architectures=["GptOssForCausalLM"], quantization_config={"quant_method": "mxfp4"}
    )
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained
    )
    monkeypatch.setattr(model_config_module, "get_sm_version", lambda: 100)
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)

    model_config = ModelConfig.from_pretrained(str(tmp_path), moe_tactic=tactic)

    assert model_config.quant_config.quant_algo == quant_algo
    assert model_config.moe_backend == backend


@pytest.mark.parametrize(
    "backend, tactic, sm, quant_algo",
    [
        pytest.param("AUTO", None, 100, QuantAlgo.W4A8_MXFP4_MXFP8, id="auto-sm100"),
        pytest.param("AUTO", "trtllm_gen.w4a16_mxfp4", 100, QuantAlgo.W4A16_MXFP4, id="tactic"),
    ],
)
def test_the_mxfp4_format_follows_the_request_before_the_backend_is_resolved(
    monkeypatch, backend, tactic, sm, quant_algo
):
    """How ``llm_utils`` reads an MXFP4 checkpoint, where the literal may still be AUTO."""
    from tensorrt_llm._torch import model_config as model_config_module

    monkeypatch.setattr(model_config_module, "get_sm_version", lambda: sm)
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)

    assert ModelConfig.get_mxfp4_quant_algo(backend, moe_tactic=tactic) is quant_algo


@pytest.mark.parametrize(
    "tactic, backend", [(None, "AUTO"), ("cutedsl.grouped_gemm", "CUTEDSL")], ids=str
)
def test_the_mistral_loader_builds_for_the_family_a_tactic_implies(monkeypatch, tactic, backend):
    """The Mistral loader rewrites ``from_pretrained`` and has to settle the literal too."""
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import MistralConfigLoader

    pretrained = PretrainedConfig(
        architectures=["MistralLarge3ForCausalLM"],
        quantization_config={"quant_method": "compressed-tensors", "config_groups": {"NVFP4": {}}},
    )
    monkeypatch.setattr(
        MistralConfigLoader, "_parse_mistral_config", lambda self, checkpoint_dir: ({}, pretrained)
    )

    model_config = MistralConfigLoader().load("/unused", moe_backend="AUTO", moe_tactic=tactic)

    assert model_config.quant_config.quant_algo == QuantAlgo.NVFP4
    assert model_config.moe_backend == backend


def test_a_tactic_the_registry_refuses_fails_at_load(tmp_path, monkeypatch):
    from transformers import PretrainedConfig

    from tensorrt_llm._torch import model_config as model_config_module

    pretrained = PretrainedConfig(architectures=["DummyMoeForCausalLM"])
    monkeypatch.setattr(
        model_config_module, "load_pretrained_config", lambda *args, **kwargs: pretrained
    )

    with pytest.raises(ValueError, match="unknown MoE impl token 'nosuchprovider'"):
        ModelConfig.from_pretrained(str(tmp_path), moe_tactic="nosuchprovider")


def test_model_config_sets_is_encoder_decoder_from_pretrained_config():
    model_config = ModelConfig(
        pretrained_config=make_pretrained_config(
            head_dim=4,
            is_encoder_decoder=True,
        )
    )

    assert model_config.is_encoder_decoder is True


def test_validate_encoder_decoder_kv_cache_config_accepts_v1_enc_dec():
    """Both V1 and V2 are supported as long as ``cross_kv_cache_fraction`` is set."""
    model_config = ModelConfig(
        pretrained_config=make_pretrained_config(
            head_dim=4,
            is_encoder_decoder=True,
        )
    )

    validate_encoder_decoder_kv_cache_config(
        model_config,
        _make_kv_cache_config(use_kv_cache_manager_v2=False, cross_kv_cache_fraction=0.5),
    )


@pytest.mark.parametrize("use_kv_cache_manager_v2", [False, True])
def test_validate_encoder_decoder_kv_cache_config_requires_cross_fraction(
    use_kv_cache_manager_v2: bool,
) -> None:
    model_config = ModelConfig(
        pretrained_config=make_pretrained_config(
            head_dim=4,
            is_encoder_decoder=True,
        )
    )

    with pytest.raises(ValueError, match="cross_kv_cache_fraction to be set"):
        validate_encoder_decoder_kv_cache_config(
            model_config,
            _make_kv_cache_config(use_kv_cache_manager_v2=use_kv_cache_manager_v2),
        )


@pytest.mark.parametrize("use_kv_cache_manager_v2", [False, True])
def test_validate_encoder_decoder_kv_cache_config_rejects_cross_fraction_for_decoder_only(
    use_kv_cache_manager_v2: bool,
) -> None:
    model_config = ModelConfig(
        pretrained_config=make_pretrained_config(
            head_dim=4,
            is_encoder_decoder=False,
        )
    )

    with pytest.raises(ValueError, match="should only be set for encoder-decoder models"):
        validate_encoder_decoder_kv_cache_config(
            model_config,
            _make_kv_cache_config(
                use_kv_cache_manager_v2=use_kv_cache_manager_v2, cross_kv_cache_fraction=0.5
            ),
        )


def test_validate_encoder_decoder_kv_cache_config_accepts_v2_enc_dec():
    model_config = ModelConfig(
        pretrained_config=make_pretrained_config(
            head_dim=4,
            is_encoder_decoder=True,
        )
    )

    validate_encoder_decoder_kv_cache_config(
        model_config,
        _make_kv_cache_config(use_kv_cache_manager_v2=True, cross_kv_cache_fraction=0.5),
    )


def test_copy_with_changes_the_moe_selection_on_the_copy_only():
    config = ModelConfig()
    config.moe_backend = "CUTLASS"
    config._frozen = True

    copied = config.copy_with(moe_backend="CUTEDSL", moe_tactic="cutedsl.grouped_gemm")

    assert (copied.moe_backend, copied.moe_tactic) == ("CUTEDSL", "cutedsl.grouped_gemm")
    assert (config.moe_backend, config.moe_tactic) == ("CUTLASS", None)
    assert copied._frozen
    assert copied.extra_attrs is config.extra_attrs


@pytest.mark.parametrize(
    "changes",
    [{"moe_backend": "CUTEDSL"}, {"moe_tactic": "cutedsl"}],
    ids=["backend_only", "tactic_only"],
)
def test_copy_with_refuses_half_a_moe_selection(changes):
    """A tactic left next to another backend pins what the copy is not built for."""
    with pytest.raises(ValueError, match="one MoE selection"):
        ModelConfig().copy_with(**changes)


def test_copy_with_refuses_an_attribute_model_config_lacks():
    with pytest.raises(AttributeError, match="no attribute 'quant_cfg_dict'"):
        ModelConfig().copy_with(quant_cfg_dict={})


def test_deepcopy_with_shared_extra_attrs_keeps_only_the_layer_registry_shared():
    """A sub-model's layers register in the outer model's dict; its nested configs are its own."""
    config = ModelConfig()
    config.pretrained_config = types.SimpleNamespace(architectures=["Outer"])
    config.extra_attrs["attn_layers"] = {}
    config._frozen = True

    copied = config.deepcopy_with_shared_extra_attrs()
    copied.pretrained_config.architectures = ["Inner"]

    assert copied.extra_attrs is config.extra_attrs
    assert config.pretrained_config.architectures == ["Outer"]
    assert copied._frozen


_MISTRAL_LARGE4_NUM_LAYERS = 72


def _mistral_large4_expected_config(**overrides) -> dict:
    """The language-model config adapted from the Mistral-Large-4-1T-A52B NVFP4 params.json."""
    num_layers = _MISTRAL_LARGE4_NUM_LAYERS
    nope_layer_flags = [layer % 4 == 3 for layer in range(num_layers)]
    config = {
        "_name_or_path": "",
        "architectures": ["MistralLarge4ForCausalLM"],
        "chunk_size_feed_forward": 0,
        "dtype": "bfloat16",
        "first_k_dense_replace": 1,
        "fp8_kv_cache": True,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 6144,
        "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
        "index_head_dim": 128,
        "index_n_heads": 32,
        # Layers 0-16 run their own indexer; from layer 17 on, two layers reuse
        # the previous full layer's top-k, then two run their own.
        "index_sharing": [
            "full" if layer < 17 or (layer - 17) % 4 >= 2 else "shared"
            for layer in range(num_layers)
        ],
        "index_topk": 2048,
        "indexer_nope_layer_flags": list(nope_layer_flags),
        "indexer_norm_eps": 1e-06,
        "indexer_ssmax_scaling": True,
        "intermediate_size": 24576,
        "is_encoder_decoder": False,
        "kv_lora_rank": 512,
        # Every NoPE layer after layer 35 reads layer 35's latent KV.
        "kv_source_layers": [
            35 if layer > 35 and layer % 4 == 3 else layer for layer in range(num_layers)
        ],
        "label2id": {"LABEL_0": 0, "LABEL_1": 1},
        "lerope": True,
        "max_position_embeddings": 1048576,
        "max_seq_len": 1048576,
        "model_type": "mistral_large_4",
        "moe": {"expert_model_parallel": 1, "expert_parallel": 1},
        "moe_intermediate_size": 6144,
        "moe_layer_freq": 1,
        "n_group": 1,
        "n_routed_experts": 128,
        "n_shared_experts": 1,
        "nope_layer_flags": list(nope_layer_flags),
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 4,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 64,
        "output_attentions": False,
        "output_hidden_states": False,
        "problem_type": None,
        "q_lora_rank": None,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        # dsa.fp8_kv_cache is stated as the ModelOpt KV-cache algorithm.
        "quantization_config": {
            **_mistral_large4_modelopt_quantization_config(),
            "kv_cache_quant_algo": "FP8",
        },
        "return_dict": True,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "attention_factor": 1.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 2048.0,
            "mscale_all_dim": 1,
            "original_max_position_embeddings": 512,
            "rope_theta": 10000.0,
            "rope_type": "yarn",
        },
        "rope_theta": 10000.0,
        "routed_scaling_factor": 1.0,
        "scoring_func": "softmax",
        "softmax_tanh_gating": 30.0,
        "ssmax_scaling": True,
        "tie_word_embeddings": False,
        "topk_group": 1,
        "topk_method": None,
        "v_head_dim": 128,
        "vocab_size": 204800,
        "yarn": {},
    }
    config.update(overrides)
    return config


def _mistral_large4_model_config(checkpoint_dir: Path, fp8_kv_cache: bool = True) -> ModelConfig:
    params = _mistral_large4_native_params()
    params["dsa"]["fp8_kv_cache"] = fp8_kv_cache
    (checkpoint_dir / "params.json").write_text(json.dumps(params))
    # TEP4 with the serving limits passed the way the model loader passes them.
    # moe_backend is explicit so that no GPU is needed to resolve AUTO.
    return ModelConfig.from_pretrained(
        str(checkpoint_dir),
        checkpoint_format="mistral",
        mapping=Mapping(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1),
        max_seq_len=9216,
        max_num_tokens=9216,
        moe_backend="CUTLASS",
    )


def test_mistral_large4_native_pretrained_config(tmp_path):
    from tensorrt_llm._torch.configs import MistralLarge4Config
    from tensorrt_llm._torch.pyexecutor.config_utils import is_mla

    expected = _mistral_large4_expected_config()
    model_config = _mistral_large4_model_config(tmp_path)
    pretrained_config = model_config.pretrained_config

    assert isinstance(pretrained_config, MistralLarge4Config)
    # Every key holds its expected value. transformers turns the dtype string
    # into a torch.dtype and the id2label keys into ints, and the loader
    # records the checkpoint directory as _name_or_path.
    normalized = {"_name_or_path", "dtype", "id2label"}
    for key, value in expected.items():
        if key not in normalized:
            assert getattr(pretrained_config, key) == value, key
    assert pretrained_config.dtype == torch.bfloat16
    assert pretrained_config.id2label == {0: "LABEL_0", 1: "LABEL_1"}
    assert pretrained_config._name_or_path == str(tmp_path)
    # Nothing else appears beside them (vision_config is covered by
    # test_mistral_large4_native_checkpoint): no DeepSeek-V3 default (an MTP
    # layer count, special-token ids), and the serving limits stay on
    # ModelConfig.
    public = {key for key in vars(pretrained_config) if not key.startswith("_")}
    assert public - expected.keys() <= {"transformers_version", "vision_config"}
    assert not hasattr(pretrained_config, "num_nextn_predict_layers")
    assert pretrained_config.head_dim == 128
    assert pretrained_config.max_seq_len == 1048576
    assert model_config.max_seq_len == 9216
    assert is_mla(pretrained_config)


def test_mistral_large4_derives_dsa_with_shared_indexers(tmp_path):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
        DSACacheManagerV2,
        derive_indexer_k_cache_layer_mask,
    )
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig

    model_config = _mistral_large4_model_config(tmp_path)
    pretrained_config = model_config.pretrained_config
    sparse_config = model_config.sparse_attention_config

    assert type(sparse_config) is DeepSeekSparseAttentionConfig
    assert sparse_config.index_n_heads == 32
    assert sparse_config.index_head_dim == 128
    assert sparse_config.index_topk == 2048
    assert sparse_config.indexer_k_dtype == "fp8"
    assert sparse_config.indexer_rope_interleave is True

    # Exactly the 'full' layers own an indexer-K cache; the 'shared' ones reuse
    # the previous full layer's top-k.
    index_sharing = pretrained_config.index_sharing
    indexer_layers = derive_indexer_k_cache_layer_mask(
        sparse_config, pretrained_config, _MISTRAL_LARGE4_NUM_LAYERS
    )
    assert indexer_layers == [role == "full" for role in index_sharing]
    assert sum(indexer_layers) == 44

    # The engine resolves the DSA V2 manager; the modeling_v2 targets build their own
    # subclass of it in its place.
    assert get_kv_cache_manager_cls(model_config, KvCacheConfig()) is DSACacheManagerV2


def test_mistral_large4_quantization(tmp_path):
    quant_config = _mistral_large4_model_config(tmp_path).quant_config

    assert quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert quant_config.group_size == 16
    assert quant_config.kv_cache_quant_algo == QuantAlgo.FP8


@pytest.mark.parametrize(
    ("fp8_kv_cache", "kv_cache_dtype", "expected"),
    [
        pytest.param(True, "auto", QuantAlgo.FP8, id="checkpoint_fp8_auto"),
        pytest.param(True, "nvfp4", QuantAlgo.NVFP4, id="checkpoint_fp8_explicit_nvfp4"),
        pytest.param(False, "auto", None, id="checkpoint_bf16_auto"),
        pytest.param(False, "fp8", QuantAlgo.FP8, id="checkpoint_bf16_explicit_fp8"),
    ],
)
def test_mistral_large4_fp8_kv_cache_resolves_kv_cache_quant(
    tmp_path, fp8_kv_cache, kv_cache_dtype, expected
):
    # `fp8_kv_cache` is the checkpoint's KV policy, as an hf_quant_config
    # kv_cache_quant_algo would be: 'auto' keeps it, an explicit dtype wins.
    model_config = _mistral_large4_model_config(tmp_path, fp8_kv_cache=fp8_kv_cache)
    validate_and_set_kv_cache_quant(model_config, kv_cache_dtype)
    assert model_config.quant_config.kv_cache_quant_algo == expected


@pytest.mark.parametrize(
    ("kv_cache_dtype", "expected"),
    [
        pytest.param("auto", QuantAlgo.FP8, id="auto"),
        pytest.param("nvfp4", QuantAlgo.NVFP4, id="explicit_nvfp4"),
    ],
)
def test_mistral_large4_fp8_kv_cache_reaches_llm_args(tmp_path, kv_cache_dtype, expected):
    # llm.args.quant_config reports the same KV policy the engine runs with.
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import ModelLoader

    (tmp_path / "params.json").write_text(json.dumps(_mistral_large4_native_params()))
    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        checkpoint_format="mistral",
        kv_cache_config=KvCacheConfig(dtype=kv_cache_dtype),
    )

    assert ModelLoader(llm_args)._update_from_hf_quant_config() is True
    assert llm_args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert llm_args.quant_config.kv_cache_quant_algo == expected


def _mistral_large4_modelopt_quantization_config() -> dict:
    """The inline ModelOpt config of the Mistral-Large-4-1T-A52B NVFP4 export, keyed by Mistral
    module names: NVFP4 routed experts, FP8_PB_WO (block-128 FP8) linears, nothing else."""
    fp8 = {"quant_algo": "FP8_PB_WO"}
    layers = {
        f"layers.{layer}.experts": {"quant_algo": "NVFP4", "group_size": 16}
        for layer in range(1, _MISTRAL_LARGE4_NUM_LAYERS)
    }
    for layer in range(_MISTRAL_LARGE4_NUM_LAYERS):
        layers[f"layers.{layer}.attention.wq"] = fp8
        layers[f"layers.{layer}.attention.wo"] = fp8
        if layer < 17 or layer % 4 in (0, 3):
            layers[f"layers.{layer}.attention.indexer.wq_b"] = fp8
        mlp = "feed_forward" if layer == 0 else "shared_experts"
        for w in ("w1", "w2", "w3"):
            layers[f"layers.{layer}.{mlp}.{w}"] = fp8
    return {
        "group_size": 16,
        "ignore": [],
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "quantized_layers": layers,
    }


def test_mistral_large4_modelopt_mixed_precision_keeps_quantized_layers(tmp_path):
    # The engine and the LLM API each normalise their own copy of the ModelOpt config; the
    # config the modeling_v2 router reads keeps the map exactly as params.json states it.
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import ModelLoader

    quantization_config = _mistral_large4_modelopt_quantization_config()
    (tmp_path / "params.json").write_text(json.dumps(_mistral_large4_native_params()))
    model_config = ModelConfig.from_pretrained(
        str(tmp_path),
        checkpoint_format="mistral",
        mapping=Mapping(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1),
        max_seq_len=32768,
        max_num_tokens=32768,
        moe_backend="CUTLASS",
    )
    validate_and_set_kv_cache_quant(model_config, "fp8")

    quant_config = model_config.quant_config
    assert quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert quant_config.group_size == 16
    layers = model_config.quant_config_dict
    assert set(layers) == set(quantization_config["quantized_layers"])
    algos = [(q.quant_algo, q.group_size) for q in layers.values()]
    assert algos.count((QuantAlgo.NVFP4, 16)) == 71
    assert algos.count((QuantAlgo.FP8_BLOCK_SCALES, None)) == 404
    # The adapter adds only the KV-cache algorithm that dsa.fp8_kv_cache states.
    assert model_config.pretrained_config.quantization_config == {
        **quantization_config,
        "kv_cache_quant_algo": "FP8",
    }

    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        checkpoint_format="mistral",
        kv_cache_config=KvCacheConfig(dtype="fp8"),
    )
    assert ModelLoader(llm_args)._update_from_hf_quant_config() is True
    assert llm_args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert llm_args.quant_config.group_size == 16


def _mistral_large4_native_params() -> dict:
    layers = _MISTRAL_LARGE4_NUM_LAYERS
    params = {
        "dim": 6144,
        "n_layers": layers,
        "n_heads": 64,
        "n_kv_heads": 64,
        "head_dim": 128,
        "hidden_dim": 24576,
        "norm_eps": 1e-5,
        "vocab_size": 204800,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "q_lora_rank": None,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "nope": "rope,rope,rope,nope",
        "ssmax_scaling": True,
        "lerope": True,
        "softmax_tanh_gating": 30.0,
        "rope_theta": 10000.0,
        "yarn": {
            "original_max_position_embeddings": 512,
            "factor": 2048,
            "apply_scale": False,
            "beta": 32,
            "alpha": 1,
        },
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 1,
            "num_experts": 128,
            "num_experts_per_tok": 4,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 1.0,
            "expert_hidden_dim": 6144,
            "num_shared_experts": 1,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 32,
            "head_dim": 128,
            "match_nope": True,
            "ssmax_scaling": True,
            "norm_eps": 1e-6,
            "sharing": ",".join(
                "full" if i < 17 or i % 4 in (0, 3) else "shared" for i in range(layers)
            ),
            "fp8_kv_cache": True,
        },
        "kv_sharing": {
            "source_layers_str": ",".join(
                str(35 if i > 35 and i % 4 == 3 else i) for i in range(layers)
            )
        },
        "vision_encoder": {"hidden_size": 2048},
        "quantization_config": _mistral_large4_modelopt_quantization_config(),
    }
    return params


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_mistral_large4_native_checkpoint(tmp_path, kv_cache_dtype):
    from tensorrt_llm._torch.configs import MistralLarge4Config
    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import (
        MistralConfigLoader,
        adapt_config_dict,
    )
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import ModelLoader

    params = _mistral_large4_native_params()
    (tmp_path / "params.json").write_text(json.dumps(params))
    original = deepcopy(params)
    config = adapt_config_dict(params)
    assert params == original
    expected = _mistral_large4_expected_config()
    for field in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "moe_intermediate_size",
        "n_routed_experts",
        "n_shared_experts",
        "num_experts_per_tok",
        "first_k_dense_replace",
        "moe_layer_freq",
        "scoring_func",
        "nope_layer_flags",
        "kv_source_layers",
        "index_sharing",
        "indexer_nope_layer_flags",
        "indexer_norm_eps",
        "indexer_ssmax_scaling",
        "fp8_kv_cache",
        "quantization_config",
    ):
        assert getattr(config, field) == expected[field], field
    assert config.rope_parameters == expected["rope_parameters"]
    assert config.index_topk_pattern.count("F") == 44
    assert not hasattr(config, "vision_encoder")
    assert config.vision_config.hidden_size == 2048
    assert type(config).from_dict(config.to_dict()).vision_config.hidden_size == 2048
    assert not hasattr(config, "num_nextn_predict_layers")
    # Native parsing is selected explicitly in both the client and engine paths.
    assert isinstance(
        load_pretrained_config(str(tmp_path), checkpoint_format="mistral"),
        MistralLarge4Config,
    )
    assert isinstance(
        ModelLoader.load_hf_model_config(str(tmp_path), checkpoint_format="mistral"),
        MistralLarge4Config,
    )
    from tensorrt_llm._torch.pyexecutor.model_loader import construct_checkpoint_loader

    # The checkpoint is read through the `mistral` format, as every Mistral-native one is;
    # its modeling_v2 targets load the weights from the checkpoint's files themselves.
    checkpoint_loader = construct_checkpoint_loader(None, "mistral")
    assert checkpoint_loader.checkpoint_format == "mistral"
    assert isinstance(checkpoint_loader.config_loader, MistralConfigLoader)
    model_config = checkpoint_loader.load_config(
        str(tmp_path),
        mapping=Mapping(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1),
        max_seq_len=32768,
        max_num_tokens=32768,
        moe_backend="CUTLASS",
    )
    assert model_config.pretrained_config.max_seq_len == 1048576
    assert model_config.max_seq_len == 32768
    assert isinstance(model_config.sparse_attention_config, DeepSeekSparseAttentionConfig)
    assert model_config.sparse_attention_config.index_n_heads == 32
    assert model_config.sparse_attention_config.index_topk == 2048
    assert model_config.sparse_attention_config.indexer_rope_interleave is True
    assert model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert model_config.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert len(model_config.quant_config_dict) == len(
        expected["quantization_config"]["quantized_layers"]
    )
    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        checkpoint_format="mistral",
        kv_cache_config=KvCacheConfig(dtype=kv_cache_dtype),
    )
    assert ModelLoader(llm_args)._update_from_hf_quant_config() is True
    assert llm_args.quant_config.quant_algo == model_config.quant_config.quant_algo
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert json.loads((tmp_path / "params.json").read_text()) == original
    assert not (tmp_path / "config.json").exists()


@pytest.mark.parametrize("field", ["nope", "yarn"])
def test_mistral_large4_invalid_native_patterns(field):
    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import adapt_config_dict

    params = _mistral_large4_native_params()
    if field == "nope":
        params["nope"] = "rope,unknown"
    else:
        params["yarn"]["apply_scale"] = True
    with pytest.raises(ValueError):
        adapt_config_dict(params)


def test_deepseek_v32_dsa_derivation_ignores_mistral_large4_keys(tmp_path):
    # The DeepSeek-V3.2 derivation is unchanged: every layer runs its own
    # indexer, the indexer rope is NeoX, and only a quant config states a KV
    # policy.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV32ForCausalLM"],
                "model_type": "deepseek_v32",
                "num_hidden_layers": 4,
                "index_n_heads": 64,
                "index_head_dim": 128,
                "index_topk": 2048,
                "fp8_kv_cache": True,
                "index_sharing": ["full", "shared", "shared", "shared"],
                "quantization_config": {
                    "activation_scheme": "dynamic",
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            }
        )
    )
    model_config = ModelConfig.from_pretrained(str(tmp_path), moe_backend="CUTLASS")
    sparse_config = model_config.sparse_attention_config

    assert sparse_config.algorithm == "dsa"
    assert sparse_config.indexer_rope_interleave is False
    assert all(
        sparse_config.to_sparse_params(
            pretrained_config=model_config.pretrained_config, layer_idx=layer
        ).is_full_indexer_layer
        for layer in range(4)
    )
    assert model_config.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert model_config.quant_config.kv_cache_quant_algo is None


def test_dsa_indexer_config_property_derives_sparse_attention_config(tmp_path, monkeypatch):
    """Any config exposing ``dsa_indexer_config`` derives ``DeepSeekSparseAttentionConfig``."""
    import transformers

    sub_cfg = types.SimpleNamespace(
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        indexer_rope_interleave=True,
    )
    composite_cfg = types.SimpleNamespace(
        architectures=["CustomDsaForCausalLM"],
        model_type="custom_dsa",
        num_hidden_layers=4,
        dsa_indexer_config=sub_cfg,
    )
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", lambda *args, **kwargs: composite_cfg
    )
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["CustomDsaForCausalLM"]}))

    mc = ModelConfig.from_pretrained(str(tmp_path), moe_backend="CUTLASS")
    assert type(mc.sparse_attention_config) is DeepSeekSparseAttentionConfig
    assert mc.sparse_attention_config.index_n_heads == 32
    assert mc.sparse_attention_config.index_head_dim == 128
    assert mc.sparse_attention_config.index_topk == 2048
    assert mc.sparse_attention_config.indexer_rope_interleave is True

    # Explicitly passing index_topk=None falls back to dsa_config.index_topk,
    # while explicitly overriding indexer_rope_interleave=False is preserved.
    override = DeepSeekSparseAttentionConfig(index_topk=None, indexer_rope_interleave=False)
    mc2 = ModelConfig.from_pretrained(
        str(tmp_path), moe_backend="CUTLASS", sparse_attention_config=override
    )
    assert mc2.sparse_attention_config.index_topk == 2048
    assert mc2.sparse_attention_config.indexer_rope_interleave is False

    # Passing an override that omits indexer_rope_interleave keeps the checkpoint value,
    # while honoring an explicit index_topk override.
    mc3 = ModelConfig.from_pretrained(
        str(tmp_path),
        moe_backend="CUTLASS",
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_topk=256),
    )
    assert mc3.sparse_attention_config.index_topk == 256
    assert mc3.sparse_attention_config.indexer_rope_interleave is True


@pytest.mark.parametrize(
    "sparse_override, expected_topk",
    [
        (DeepSeekV4SparseAttentionConfig(), 1024),
        (DeepSeekV4SparseAttentionConfig(index_topk=None), 1024),
        (DeepSeekV4SparseAttentionConfig(index_topk=256), 256),
    ],
)
def test_deepseek_v4_index_topk_unset_none_and_explicit_int(
    tmp_path, monkeypatch, sparse_override, expected_topk
):
    """DeepSeek-V4 keeps checkpoint ``index_topk`` when unset or ``None`` and honors explicit ints."""
    import transformers

    v4_cfg = types.SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        model_type="deepseek_v4",
        num_hidden_layers=4,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=1024,
        window_size=128,
        sliding_window=128,
        compress_ratios=[1, 1, 1, 1],
        dsa_indexer_config=types.SimpleNamespace(
            index_n_heads=16,
            index_head_dim=64,
            index_topk=512,
        ),
    )
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *args, **kwargs: v4_cfg)
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["DeepseekV4ForCausalLM"]}))

    mc = ModelConfig.from_pretrained(
        str(tmp_path), moe_backend="CUTLASS", sparse_attention_config=sparse_override
    )
    assert isinstance(mc.sparse_attention_config, DeepSeekV4SparseAttentionConfig)
    assert mc.sparse_attention_config.index_topk == expected_topk


@pytest.fixture
def isolated_hf_remote_code_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Populate a temporary HF remote-code cache and simulate a stale negative import-cache entry."""
    import sys

    import transformers.dynamic_module_utils as dyn_utils
    import transformers.utils as tf_utils

    from tensorrt_llm._torch import model_config as model_config_mod

    model_dir = tmp_path / "dummy_remote_model"
    model_dir.mkdir()
    (model_dir / "helper_mod.py").write_text("HELPER_VALUE = 42\n", encoding="utf-8")
    (model_dir / "entry_mod.py").write_text(
        "from .helper_mod import HELPER_VALUE\nclass DummyRemoteClass:\n    value = HELPER_VALUE\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "hf_modules_cache"
    cache_str = str(cache_dir)
    orig_hf_cache = str(tf_utils.HF_MODULES_CACHE)
    isolated_path = [
        cache_str,
        *[entry for entry in sys.path if entry not in (cache_str, orig_hf_cache)],
    ]

    monkeypatch.setattr(model_config_mod, "HF_MODULES_CACHE", cache_str)
    monkeypatch.setattr(tf_utils, "HF_MODULES_CACHE", cache_str)
    monkeypatch.setattr(dyn_utils, "HF_MODULES_CACHE", cache_str)
    monkeypatch.setattr(sys, "path", isolated_path)
    monkeypatch.setattr(sys, "path_importer_cache", {})

    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "transformers_modules" or name.startswith("transformers_modules.")
    }

    def _clear_transformers_modules() -> None:
        for name in list(sys.modules):
            if name == "transformers_modules" or name.startswith("transformers_modules."):
                sys.modules.pop(name, None)

    try:
        # Pre-populate the cache as if another rank already copied the files, then
        # clear sys.modules and poison sys.path_importer_cache for cache_str.
        dyn_utils.get_class_from_dynamic_module("entry_mod.DummyRemoteClass", str(model_dir))
        _clear_transformers_modules()
        sys.path_importer_cache[cache_str] = None
        yield cache_dir, model_dir
    finally:
        _clear_transformers_modules()
        sys.modules.update(saved_modules)


@pytest.mark.parametrize(
    "lock_path",
    ["contended_waiter", "free_lock_filled_cache", "no_usable_lock"],
)
def test_hf_remote_code_lock_invalidates_import_caches(
    monkeypatch: pytest.MonkeyPatch,
    isolated_hf_remote_code_cache: tuple[Path, Path],
    lock_path: str,
):
    """Every hf_remote_code_lock path refreshes stale import caches for remote modules."""
    import errno

    import filelock
    import transformers.dynamic_module_utils as dyn_utils

    from tensorrt_llm._torch import model_config as model_config_mod

    cache_dir, model_dir = isolated_hf_remote_code_cache

    if lock_path == "contended_waiter":
        external_lock = filelock.FileLock(str(cache_dir / "hf_remote_code.lock"))
        external_lock.acquire(timeout=5)
        saw_contention = False
        entered_blocking_wait = False
        orig_try_take = model_config_mod._try_take_lock
        orig_acquire = filelock.BaseFileLock.acquire

        def _spy_try_take(lock_obj):
            nonlocal saw_contention
            acquired = orig_try_take(lock_obj)
            if not acquired:
                saw_contention = True
            return acquired

        def _release_on_blocking_wait(self, timeout=-1, *args, **kwargs):
            nonlocal entered_blocking_wait
            if self is not external_lock and timeout != 0 and saw_contention:
                entered_blocking_wait = True
                if external_lock.is_locked:
                    external_lock.release()
            return orig_acquire(self, timeout=timeout, *args, **kwargs)

        monkeypatch.setattr(model_config_mod, "_try_take_lock", _spy_try_take)
        monkeypatch.setattr(filelock.BaseFileLock, "acquire", _release_on_blocking_wait)

        try:
            with model_config_mod.hf_remote_code_lock(timeout=5):
                cls = dyn_utils.get_class_from_dynamic_module(
                    "entry_mod.DummyRemoteClass", str(model_dir)
                )
                assert cls.value == 42
        finally:
            if external_lock.is_locked:
                external_lock.release()

        assert saw_contention
        assert entered_blocking_wait
        return

    if lock_path == "no_usable_lock":

        def _deny_all_locks(self, *args, **kwargs):
            raise PermissionError(errno.EACCES, f"lock denied: {self.lock_file}")

        monkeypatch.setattr(filelock.BaseFileLock, "acquire", _deny_all_locks)

    with model_config_mod.hf_remote_code_lock(timeout=5):
        cls = dyn_utils.get_class_from_dynamic_module("entry_mod.DummyRemoteClass", str(model_dir))
        assert cls.value == 42


def test_hf_remote_code_lock_and_worker_init_tolerate_cache_permission_denial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A populated cache remains importable when cache marker and lock writes raise EACCES."""
    import errno
    import importlib
    import sys
    import tempfile

    import filelock
    import transformers.dynamic_module_utils as dyn_utils
    import transformers.utils as tf_utils

    from tensorrt_llm._torch import model_config as model_config_mod
    from tensorrt_llm.executor import base_worker

    cache_dir = tmp_path / "eacces_hf_modules_cache"
    pkg_dir = cache_dir / "eacces_cached_pkg"
    pkg_dir.mkdir(parents=True)
    # Intentionally omit cache_dir / "__init__.py" to match a populated cache
    # directory without a root marker where writes are denied with EACCES.
    (pkg_dir / "__init__.py").touch()
    (pkg_dir / "helper_mod.py").write_text("CACHED_VALUE = 7\n", encoding="utf-8")
    (pkg_dir / "entry_mod.py").write_text(
        "from .helper_mod import CACHED_VALUE\nVALUE = CACHED_VALUE\n",
        encoding="utf-8",
    )

    fallback_tmp = tmp_path / "fallback_tmp"
    fallback_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(fallback_tmp))

    cache_str = str(cache_dir)
    monkeypatch.setattr(model_config_mod, "HF_MODULES_CACHE", cache_str)
    monkeypatch.setattr(tf_utils, "HF_MODULES_CACHE", cache_str)
    monkeypatch.setattr(dyn_utils, "HF_MODULES_CACHE", cache_str)
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != cache_str])
    monkeypatch.setattr(sys, "path_importer_cache", {})

    orig_touch = Path.touch
    orig_acquire = filelock.BaseFileLock.acquire

    def _deny_cache_touch(self, *args, **kwargs):
        if str(self).startswith(cache_str):
            raise PermissionError(errno.EACCES, f"cache write denied: {self}")
        return orig_touch(self, *args, **kwargs)

    def _deny_cache_lock(self, *args, **kwargs):
        if str(self.lock_file).startswith(cache_str):
            raise PermissionError(errno.EACCES, f"cache lock denied: {self.lock_file}")
        return orig_acquire(self, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", _deny_cache_touch)
    monkeypatch.setattr(filelock.BaseFileLock, "acquire", _deny_cache_lock)

    try:
        base_worker._init_hf_modules()
        assert cache_str in sys.path
        assert not (cache_dir / "__init__.py").exists()

        with model_config_mod.hf_remote_code_lock(timeout=5):
            assert (fallback_tmp / "hf_remote_code.lock").exists()
            mod = importlib.import_module("eacces_cached_pkg.entry_mod")
            assert mod.VALUE == 7
    finally:
        for name in list(sys.modules):
            if name == "eacces_cached_pkg" or name.startswith("eacces_cached_pkg."):
                sys.modules.pop(name, None)


def _make_nemotron_h_config(
    architecture: str, pattern: str = "M-M-*", **extra: object
) -> types.SimpleNamespace:
    cfg = make_pretrained_config(
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=64,
        num_hidden_layers=len(pattern),
    )
    cfg.architectures = [architecture]
    cfg.hybrid_override_pattern = pattern
    cfg.ssm_state_size = 128
    cfg.conv_kernel = 4
    cfg.mamba_num_heads = 8
    cfg.n_groups = 4
    cfg.mamba_head_dim = 64
    cfg.torch_dtype = torch.bfloat16
    for key, value in extra.items():
        setattr(cfg, key, value)
    return cfg


def _make_qwen3_next_config() -> types.SimpleNamespace:
    layer_types = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    cfg = make_pretrained_config(
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=64,
        num_hidden_layers=len(layer_types),
    )
    cfg.architectures = ["Qwen3NextForCausalLM"]
    cfg.layer_types = layer_types
    cfg.linear_key_head_dim = 64
    cfg.linear_conv_kernel_dim = 4
    cfg.linear_num_value_heads = 8
    cfg.linear_num_key_heads = 4
    cfg.linear_value_head_dim = 64
    cfg.torch_dtype = torch.bfloat16
    return cfg


@pytest.mark.parametrize(
    ("pretrained_config", "expected_layers", "expected_attn_layers", "expected_pp2_rank1_first"),
    [
        (_make_nemotron_h_config("NemotronHForCausalLM", "M-M-*"), 5, 1, 3),
        (_make_qwen3_next_config(), 4, 2, 2),
        (make_pretrained_config(head_dim=64, num_hidden_layers=4), 4, 4, 2),
    ],
    ids=["nemotron_h", "qwen3_next", "pure_attention"],
)
def test_get_bindings_model_config_num_lora_layers_covers_hybrid_layers(
    pretrained_config: types.SimpleNamespace,
    expected_layers: int,
    expected_attn_layers: int,
    expected_pp2_rank1_first: int,
) -> None:
    model_config = ModelConfig(pretrained_config=pretrained_config)
    bindings_cfg = model_config.get_bindings_model_config(tokens_per_block=32)

    assert bindings_cfg.num_attention_layers(1) == expected_attn_layers
    assert bindings_cfg.num_lora_layers(1, 0) == expected_layers
    assert bindings_cfg.first_lora_layer(2, 1) == expected_pp2_rank1_first


def test_get_bindings_model_config_num_lora_layers_shortcut_and_mtp() -> None:
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutForCausalLM
    from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    shortcut_cfg = NemotronShortcutTextConfig(
        dtype=torch.bfloat16,
        num_nextn_predict_layers=2,
        mtp_use_repeated_layer=True,
    )
    plain = ModelConfig(pretrained_config=shortcut_cfg).get_bindings_model_config(
        tokens_per_block=32
    )
    assert plain.num_attention_layers(1) == 1
    assert plain.num_lora_layers(1, 0) == shortcut_cfg.num_hidden_layers

    spec = MTPDecodingConfig(max_draft_len=2)
    update_spec_config_from_model_config(spec, shortcut_cfg, ShortcutForCausalLM)
    with_mtp = ModelConfig(
        pretrained_config=shortcut_cfg, spec_config=spec
    ).get_bindings_model_config(tokens_per_block=32)
    assert with_mtp.num_attention_layers(1) == 2
    assert with_mtp.num_lora_layers(1, 0) == shortcut_cfg.num_hidden_layers + 1
