# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 registration: checkpoint detection, pipeline_config keys, routing and the pipeline config."""

import json

import pytest
import torch
from safetensors.torch import save_file

# Registers every pipeline as loading does; Praxis-1 registers through register_pipelines().
import tensorrt_llm._torch.visual_gen.models  # noqa: F401
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import pipeline_registry
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.praxis1 import Praxis1Pipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import (
    PIPELINE_REGISTRY,
    AutoPipeline,
    load_registered_root_config,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BatchingConfig,
    CpuOffloadConfig,
    CudaGraphConfig,
    ParallelConfig,
    RuntimeLoRAConfig,
    TeaCacheConfig,
    VAEConfig,
    VisualGenArgs,
)

pytestmark = pytest.mark.cpu_only

NATIVE = {"model_type": "praxis", "format_version": 2, "embodiment": "single_arm"}


def _checkpoint(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_entry_metadata():
    entry = PIPELINE_REGISTRY["Praxis1Pipeline"]
    assert entry.pipeline_cls is Praxis1Pipeline
    assert entry.config_types == ["praxis"]
    assert entry.router is pipeline_registry.route
    assert entry.hf_ids == ["runwayml/praxis-1-droid", "runwayml/praxis-1-yam"]
    assert set(entry.defaults) == {"text_encoder_path", "vae_path"}
    assert "*.safetensors" in entry.download_patterns


@pytest.mark.parametrize(
    "config",
    [NATIVE, {"type": "praxis", "model_config": NATIVE}, {"type": {}, **NATIVE}],
    ids=["native", "lerobot", "native_beside_an_object"],
)
def test_root_config_detection(tmp_path, config):
    checkpoint = _checkpoint(tmp_path, config)
    assert AutoPipeline._detect_from_checkpoint(checkpoint) == "Praxis1Pipeline"
    name, loaded = load_registered_root_config(checkpoint)
    assert name == "Praxis1Pipeline" and loaded == config


def test_unregistered_root_config_is_not_detected(tmp_path):
    checkpoint = _checkpoint(tmp_path, {"model_type": "pi0"})
    assert load_registered_root_config(checkpoint) is None
    with pytest.raises(ValueError, match="Cannot detect pipeline type"):
        AutoPipeline._detect_from_checkpoint(checkpoint)


def test_list_valued_root_config_falls_back_to_embedded_metadata(tmp_path):
    # A native LTX-2 checkpoint names its pipeline in the safetensors metadata.
    native = {"transformer": {}, "vae": {}}
    save_file({}, str(tmp_path / "model.safetensors"), metadata={"config": json.dumps(native)})
    checkpoint = _checkpoint(tmp_path, {"type": ["ltx"]})
    assert load_registered_root_config(checkpoint) is None
    assert AutoPipeline._detect_from_checkpoint(checkpoint) == "LTX2Pipeline"


def test_manifest_wins_over_root_config(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "WanPipeline"}))
    checkpoint = _checkpoint(tmp_path, NATIVE)
    assert AutoPipeline._detect_from_checkpoint(checkpoint) == "WanPipeline"


@pytest.mark.parametrize("sm", [100, 120])
def test_route_claims_bf16_single_gpu(monkeypatch, sm):
    monkeypatch.setattr(pipeline_registry, "_sm_version", lambda: sm)
    assert pipeline_registry.route(DiffusionPipelineConfig(), "") is Praxis1Pipeline


def test_the_router_reads_the_gpu_this_process_loads_on(monkeypatch):
    """Not device 0: a worker on the SM120 GPU 1 of a node whose GPU 0 is SM100 routes for SM120."""
    capability = {0: (10, 0), 1: (12, 0)}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability[device])
    assert pipeline_registry._sm_version() == 120
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pipeline_registry._sm_version() == -1


@pytest.mark.parametrize("sm", [80, 89, 90, 103, 110, 121])
def test_route_rejects_other_gpus(monkeypatch, sm):
    monkeypatch.setattr(pipeline_registry, "_sm_version", lambda: sm)
    with pytest.raises(NotImplementedError, match=r"SM versions \[100, 120\]"):
        pipeline_registry.route(DiffusionPipelineConfig(), "")


@pytest.mark.parametrize(
    "sizes",
    [
        {"tp_size": 2},
        {"ulysses_size": 2},
        {"ring_size": 2},
        {"attn2d_size": (2, 1)},
        {"cfg_size": 2},
        {"parallel_vae_size": 2},
        {"text_encoder_tp_size": 2},
    ],
    ids=lambda sizes: next(iter(sizes)),
)
def test_route_rejects_parallel_layouts(sizes):
    config = DiffusionPipelineConfig(parallel=ParallelConfig(**sizes))
    with pytest.raises(NotImplementedError, match="one GPU"):
        pipeline_registry.route(config, "")


# Deployment options the functional target refuses rather than ignores, with the refusal's wording.
# The loading path below covers the other refusals.
UNSUPPORTED = {
    "quantization": ({"quant_config": QuantConfig(quant_algo=QuantAlgo.NVFP4)}, "BF16 only"),
    "per_layer_quantization": (
        {"quant_config_dict": {"blocks.0": QuantConfig(quant_algo=QuantAlgo.NVFP4)}},
        "unsupported override",
    ),
    "lora": ({"runtime_lora": RuntimeLoRAConfig(path="lora.safetensors")}, "runtime LoRA"),
}


@pytest.mark.parametrize("option", list(UNSUPPORTED))
def test_route_refuses_unsupported_options(option):
    fields, match = UNSUPPORTED[option]
    with pytest.raises(NotImplementedError, match=match):
        pipeline_registry.route(DiffusionPipelineConfig(**fields), "")


# Refusals through the public loading path: VisualGenArgs -> pipeline config -> AutoPipeline.
LOADING_ARGS = {
    "cpu_offload": ({"cpu_offload_config": CpuOffloadConfig(enable=True)}, "CPU offload"),
    "cuda_graphs": ({"cuda_graph_config": CudaGraphConfig(enable=True)}, "CUDA graphs"),
    "step_cache": ({"cache_config": TeaCacheConfig()}, "step caching"),
    "attention": ({"attention_config": AttentionConfig(backend="TRTLLM")}, "attention_config"),
    "batching": ({"batching_config": BatchingConfig(max_batch_size=2)}, "max_batch_size"),
}


def _resolve(checkpoint, **args):
    config = DiffusionPipelineConfig.from_pretrained(
        checkpoint, args=VisualGenArgs(model=checkpoint, **args)
    )
    return AutoPipeline.resolve_class(config, checkpoint)


def test_loading_path_routes_a_praxis_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_registry, "_sm_version", lambda: 120)
    assert _resolve(_checkpoint(tmp_path, NATIVE)) is Praxis1Pipeline


@pytest.mark.parametrize("option", list(LOADING_ARGS))
def test_loading_path_refuses_unsupported_options(tmp_path, option):
    args, match = LOADING_ARGS[option]
    with pytest.raises(NotImplementedError, match=match):
        _resolve(_checkpoint(tmp_path, NATIVE), **args)


@pytest.mark.parametrize("sm", [100, 120])
def test_full_precision_vae_override_is_accepted(tmp_path, monkeypatch, sm):
    monkeypatch.setattr(pipeline_registry, "_sm_version", lambda: sm)
    checkpoint = _checkpoint(tmp_path, NATIVE)
    full_precision = VAEConfig(quant_conv_config=QuantConfig(quant_algo=None))
    assert _resolve(checkpoint, vae_config=full_precision) is Praxis1Pipeline
    # NVFP4 stays refused: by the VAE check of the loading path and by the router itself.
    nvfp4 = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    with pytest.raises(ValueError, match="NVFP4 VAE is not supported by Praxis1Pipeline"):
        _resolve(checkpoint, vae_config=VAEConfig(quant_conv_config=nvfp4))
    with pytest.raises(NotImplementedError, match=r"BF16 only; VAE quantization \(NVFP4\)"):
        pipeline_registry.route(DiffusionPipelineConfig(vae_conv_quant_config=nvfp4), checkpoint)


def test_pipeline_config_from_a_root_config(tmp_path):
    checkpoint = _checkpoint(tmp_path, NATIVE)
    config = DiffusionPipelineConfig.from_pretrained(checkpoint, device="cpu")
    assert config.primary_pretrained_config.model_type == "praxis"
    assert config.primary_pretrained_config._name_or_path == checkpoint
    assert list(config.model_configs) == ["transformer"]
