# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of ``linear_attention_config.keep_fp8_qkvz`` on the Qwen3.5/3.6 loading path.

* The exclude-modules helper stops excluding the packed ``in_proj_qkvz`` only when the option is set
  and the checkpoint is FP8 block-scale, and leaves every other exclusion alone.
* The weight mapper keeps the packed ``in_proj_qkvz`` in FP8 with FP32 block scales when the option is
  set, and raises (never silently ignores it) on a checkpoint that is not native FP8 block-scale.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.checkpoints.hf.qwen3_5_weight_mapper import Qwen3_5MoeHfWeightMapper
from tensorrt_llm._torch.models.modeling_qwen3_5 import _keep_fp8_linear_attn_qkvz
from tensorrt_llm.llmapi.llm_args import LinearAttentionConfig
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

pytestmark = pytest.mark.cpu_only

_BLOCK = 128
_PREFIX = "model.layers.0.linear_attn"


def _model_config(quant_algo, exclude, keep):
    return SimpleNamespace(
        linear_attention_config=LinearAttentionConfig(keep_fp8_qkvz=keep),
        quant_config=QuantConfig(quant_algo=quant_algo, exclude_modules=list(exclude)),
    )


_EXCLUDE = [
    "model.layers.0.linear_attn.in_proj_qkvz",
    "model.layers.0.linear_attn.in_proj_ba",
    "model.layers.1.linear_attn.in_proj_qkvz*",
    "lm_head",
]


def test_exclude_rewrite_drops_only_the_qkvz_entries():
    cfg = _model_config(QuantAlgo.FP8_BLOCK_SCALES, _EXCLUDE, keep=True)
    _keep_fp8_linear_attn_qkvz(cfg)
    assert cfg.quant_config.exclude_modules == ["model.layers.0.linear_attn.in_proj_ba", "lm_head"]


@pytest.mark.parametrize(
    "quant_algo,keep",
    [
        (QuantAlgo.FP8_BLOCK_SCALES, False),  # option off
        (QuantAlgo.NVFP4, True),  # not a block-scale checkpoint
        (QuantAlgo.MIXED_PRECISION, True),
        (QuantAlgo.FP8, True),
    ],
)
def test_exclude_rewrite_is_a_noop_otherwise(quant_algo, keep):
    cfg = _model_config(quant_algo, _EXCLUDE, keep)
    _keep_fp8_linear_attn_qkvz(cfg)
    assert cfg.quant_config.exclude_modules == _EXCLUDE


def test_exclude_rewrite_tolerates_missing_config():
    cfg = SimpleNamespace(
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, exclude_modules=_EXCLUDE)
    )  # no linear_attention_config at all (other model families)
    _keep_fp8_linear_attn_qkvz(cfg)
    assert cfg.quant_config.exclude_modules == _EXCLUDE


# Mapper: 2 key heads x 128 -> q/k rows 256, 4 value heads x 128 -> v/z rows 512, hidden 128, so every
# projection spans whole 128-row scale blocks that divide evenly across the key-head groups.
_KEY_ROWS, _VALUE_ROWS, _HIDDEN, _VALUE_HEADS = 256, 512, 128, 4


def _make_mapper(quant_algo, keep):
    mapper = Qwen3_5MoeHfWeightMapper()
    mapper._config = SimpleNamespace(
        quant_config=QuantConfig(quant_algo=quant_algo),
        pretrained_config=SimpleNamespace(
            linear_num_key_heads=2,
            linear_key_head_dim=128,
            linear_num_value_heads=_VALUE_HEADS,
            linear_value_head_dim=128,
            torch_dtype=torch.bfloat16,
            num_experts=0,
            num_hidden_layers=1,
        ),
        mapping=SimpleNamespace(tp_size=1, tp_rank=0, enable_attention_dp=False),
        quant_config_dict=None,
        linear_attention_config=LinearAttentionConfig(keep_fp8_qkvz=keep),
    )
    return mapper


def _block_scale_weights():
    weights = {}
    for name, rows in (
        ("in_proj_q", _KEY_ROWS),
        ("in_proj_k", _KEY_ROWS),
        ("in_proj_v", _VALUE_ROWS),
        ("in_proj_z", _VALUE_ROWS),
    ):
        weights[f"{_PREFIX}.{name}.weight"] = torch.zeros(rows, _HIDDEN, dtype=torch.float8_e4m3fn)
        weights[f"{_PREFIX}.{name}.weight_scale_inv"] = torch.ones(
            rows // _BLOCK, _HIDDEN // _BLOCK, dtype=torch.bfloat16
        )
    for name in ("in_proj_b", "in_proj_a"):
        weights[f"{_PREFIX}.{name}.weight"] = torch.zeros(
            _VALUE_HEADS, _HIDDEN, dtype=torch.bfloat16
        )
    return weights


def test_mapper_keeps_qkvz_in_fp8_with_fp32_block_scales():
    out = _make_mapper(QuantAlgo.FP8_BLOCK_SCALES, keep=True).preprocess_weights(
        _block_scale_weights()
    )
    assert out[f"{_PREFIX}.in_proj_qkvz.weight"].dtype == torch.float8_e4m3fn
    assert out[f"{_PREFIX}.in_proj_qkvz.weight_scale_inv"].dtype == torch.float32


@pytest.mark.parametrize("quant_algo", [QuantAlgo.NVFP4, QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN])
def test_mapper_rejects_keep_fp8_qkvz_on_other_checkpoints(quant_algo):
    with pytest.raises(ValueError, match="keep_fp8_qkvz"):
        _make_mapper(quant_algo, keep=True).preprocess_weights(_block_scale_weights())


def test_mapper_rejects_keep_fp8_qkvz_on_modelopt_per_block_scales():
    weights = _block_scale_weights()
    for name in list(weights):
        if name.endswith(".weight_scale_inv"):  # modelopt stores [blocks_out, 1, blocks_in, 1]
            weights[name.replace("_inv", "")] = weights.pop(name).reshape(-1, 1, 1, 1)
    with pytest.raises(ValueError, match="keep_fp8_qkvz"):
        _make_mapper(QuantAlgo.FP8_BLOCK_SCALES, keep=True).preprocess_weights(weights)
