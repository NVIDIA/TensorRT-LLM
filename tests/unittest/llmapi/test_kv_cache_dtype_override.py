# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tensorrt_llm.commands.serve import get_llm_args
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi.llm_utils import ModelLoader
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only


def _write_hf_quant_config(model_dir, kv_cache_quant_algo: str = "FP8"):
    with open(model_dir / "hf_quant_config.json", "w") as f:
        json.dump(
            {
                "quantization": {
                    "quant_algo": "FP8",
                    "kv_cache_quant_algo": kv_cache_quant_algo,
                }
            },
            f,
        )


def _compressed_tensors_nvfp4_config(**overrides):
    config = {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "group_size": 16,
                },
                "input_activations": {
                    "strategy": "tensor_group",
                },
            },
        },
    }
    config.update(overrides)
    return config


def test_get_llm_args_plumbs_kv_cache_dtype():
    llm_args, _ = get_llm_args(model="dummy", kv_cache_dtype="nvfp4", gpus_per_node=1)
    assert llm_args["kv_cache_config"].dtype == "nvfp4"


def test_kv_cache_config_dtype_validation():
    cfg = KvCacheConfig(dtype="NVFP4")
    assert cfg.dtype == "nvfp4"

    cfg = KvCacheConfig(dtype="float16")
    assert cfg.dtype == "float16"

    cfg = KvCacheConfig(dtype="FP8_DS_MLA")
    assert cfg.dtype == "fp8_ds_mla"

    with pytest.raises(ValueError, match="kv_cache_config.dtype must be one of"):
        KvCacheConfig(dtype="invalid_dtype")


def test_kv_cache_config_rejects_fp8_ds_mla_pool_rebalance():
    with pytest.raises(
        ValueError,
        match=r"fp8_ds_mla.*enable_kv_pool_rebalance",
    ):
        KvCacheConfig(dtype="fp8_ds_mla", enable_kv_pool_rebalance=True)


def test_torch_llm_args_syncs_nvfp4_kv_cache_dtype(tmp_path):
    llm_args = TorchLlmArgs(model=str(tmp_path), kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4


def test_torch_llm_args_syncs_fp8_ds_mla_kv_cache_dtype(tmp_path):
    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla"),
    )
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


def test_fp8_keys_nvfp4_values(tmp_path):
    cache = KvCacheConfig(dtype="FP8_K_NVFP4_V", use_kv_cache_manager_v2=True, tokens_per_block=64)
    args = TorchLlmArgs(model=str(tmp_path), attn_backend="FLASHINFER", kv_cache_config=cache)
    assert args.kv_cache_config.dtype == "fp8_k_nvfp4_v"
    assert args.kv_cache_config.mixed_precision_kv is None
    assert args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


@pytest.mark.parametrize(
    "backend, v2, block",
    [("TRTLLM", True, 64), ("FLASHINFER", False, 64), ("FLASHINFER", True, 32)],
)
def test_reject_incompatible_fp8_keys_nvfp4_values(tmp_path, backend, v2, block):
    cache = KvCacheConfig(dtype="fp8_k_nvfp4_v", use_kv_cache_manager_v2=v2, tokens_per_block=block)
    with pytest.raises(ValueError, match="fp8_k_nvfp4_v requires"):
        TorchLlmArgs(model=str(tmp_path), attn_backend=backend, kv_cache_config=cache)


def test_update_from_hf_quant_config_keeps_auto_strict(tmp_path):
    _write_hf_quant_config(tmp_path, kv_cache_quant_algo="FP8")

    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        kv_cache_config=KvCacheConfig(dtype="auto"),
    )
    llm_args.quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
    model_loader = ModelLoader(llm_args)

    with pytest.raises(ValueError, match="conflicting with kv_cache_quant_algo"):
        model_loader._update_from_hf_quant_config()


def test_update_from_hf_quant_config_explicit_dtype_overrides(tmp_path):
    _write_hf_quant_config(tmp_path, kv_cache_quant_algo="FP8")

    llm_args = TorchLlmArgs(model=str(tmp_path), kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    model_loader = ModelLoader(llm_args)

    assert model_loader._update_from_hf_quant_config() is True
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4


def test_update_from_hf_quant_config_fp8_ds_mla_overrides(tmp_path):
    _write_hf_quant_config(tmp_path, kv_cache_quant_algo="NVFP4")

    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla"),
    )
    llm_args.quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
    model_loader = ModelLoader(llm_args)

    assert model_loader._update_from_hf_quant_config() is True
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


def test_update_from_hf_quant_config_parses_compressed_tensors_model_kwargs(tmp_path):
    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        model_kwargs={
            "quantization_config": _compressed_tensors_nvfp4_config(
                kv_cache_scheme={
                    "num_bits": 8,
                    "type": "float",
                }
            ),
        },
    )
    model_loader = ModelLoader(llm_args)

    assert model_loader._update_from_hf_quant_config() is True
    assert llm_args.quant_config.quant_algo == QuantAlgo.NVFP4
    assert llm_args.quant_config.group_size == 16
    assert llm_args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


def test_update_from_hf_quant_config_rejects_compressed_tensors_kv_conflict(tmp_path):
    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        model_kwargs={
            "quantization_config": _compressed_tensors_nvfp4_config(
                kv_cache_scheme={
                    "num_bits": 8,
                    "type": "float",
                }
            ),
        },
    )
    llm_args.quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
    model_loader = ModelLoader(llm_args)

    with pytest.raises(ValueError, match="conflicting with FP8 KV cache"):
        model_loader._update_from_hf_quant_config()
