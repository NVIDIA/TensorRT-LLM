# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

# Importing models applies every family's pipeline registration.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.fasth3.pipeline import (
    FastH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.pipeline import (
    H3BF16SM100U8Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline_registry import route
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm.visual_gen.args import AttentionConfig, ParallelConfig, VisualGenArgs

pytestmark = pytest.mark.cpu_only


def _checkpoint(path, manifest=None, family="MiniMaxH3ModularPipeline"):
    (path / "transformer").mkdir(parents=True)
    (path / "transformer/config.json").write_text(json.dumps({"_name_or_path": "upstream/model"}))
    (path / "modular_model_index.json").write_text(
        json.dumps(
            {
                "_class_name": family,
                "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"],
            }
        )
    )
    if manifest is not None:
        (path / "fastvideo_inference.json").write_text(manifest)


def test_h3_family_registers_v2_pipeline_with_its_router() -> None:
    entry = PIPELINE_REGISTRY["MiniMaxH3ModularPipeline"]
    assert entry.pipeline_cls is MiniMaxH3Pipeline
    assert entry.router is route


@pytest.mark.parametrize("value", [None, True, False])
def test_h3_pipeline_config_takes_ulysses_peer_write(tmp_path: Path, value) -> None:
    """The key defaults to true, takes a boolean and reaches the transformer's config."""
    _checkpoint(tmp_path)
    user = {} if value is None else {"ulysses_peer_write": value}
    args = VisualGenArgs(model=str(tmp_path), pipeline_config=user)
    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(str(tmp_path))
    assert resolved["ulysses_peer_write"] is (value is not False)
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path), pipeline_config=resolved)
    assert config.extra_attrs["ulysses_peer_write"] is (value is not False)


def test_only_the_h3_family_registers_ulysses_peer_write() -> None:
    """No other family registers the key, so each rejects it at load as unknown."""
    owners = [name for name, e in PIPELINE_REGISTRY.items() if "ulysses_peer_write" in e.defaults]
    assert owners == ["MiniMaxH3ModularPipeline"]
    assert len(PIPELINE_REGISTRY) > 1


def test_h3_pipeline_config_rejects_a_non_boolean_ulysses_peer_write(tmp_path: Path) -> None:
    _checkpoint(tmp_path)
    args = VisualGenArgs(model=str(tmp_path), pipeline_config={"ulysses_peer_write": "no"})
    with pytest.raises(ValueError, match="must be true or false"):
        PipelineLoader(args, device="cpu")._resolve_pipeline_config(str(tmp_path))


def test_router_warns_when_removed_v1_env_var_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.logger import logger

    _checkpoint(tmp_path / "base")
    checkpoint = str(tmp_path / "base")
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)
    config.device = "cpu"
    warnings: list[tuple[str, object]] = []
    monkeypatch.delenv("USE_CUTE_DSL_FP8_PER_TENSOR_MM", raising=False)
    monkeypatch.setenv("TLLM_VISUALGEN_MODELING2_H3", "0")
    monkeypatch.setattr(
        logger,
        "warning_once",
        lambda msg, *, key=None: warnings.append((msg, key)),
    )
    assert AutoPipeline.resolve_class(config, checkpoint) is MiniMaxH3Pipeline
    assert len(warnings) == 1
    assert "TLLM_VISUALGEN_MODELING2_H3" in warnings[0][0]
    assert warnings[0][1] == "TLLM_VISUALGEN_MODELING2_H3_removed"


def test_router_warns_when_rubin_fp8_env_var_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.logger import logger

    _checkpoint(tmp_path / "base")
    checkpoint = str(tmp_path / "base")
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)
    config.device = "cpu"
    warnings: list[tuple[str, object]] = []
    monkeypatch.delenv("TLLM_VISUALGEN_MODELING2_H3", raising=False)
    monkeypatch.setenv("USE_CUTE_DSL_FP8_PER_TENSOR_MM", "1")
    monkeypatch.setattr(
        logger,
        "warning_once",
        lambda msg, *, key=None: warnings.append((msg, key)),
    )
    assert AutoPipeline.resolve_class(config, checkpoint) is MiniMaxH3Pipeline
    assert len(warnings) == 1
    assert "USE_CUTE_DSL_FP8_PER_TENSOR_MM" in warnings[0][0]
    assert warnings[0][1] == "USE_CUTE_DSL_FP8_PER_TENSOR_MM_ignored_h3"


def test_router_selects_target_per_checkpoint(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "base")
    _checkpoint(tmp_path / "fast", '{"schema_version":"fasth3-v2"}')

    def resolve(name):
        checkpoint = str(tmp_path / name)
        config = DiffusionPipelineConfig.from_pretrained(checkpoint)
        config.device = "cpu"
        assert config.primary_pretrained_config._name_or_path == "upstream/model"
        return AutoPipeline.resolve_class(config, checkpoint), config

    base, base_config = resolve("base")
    assert base is MiniMaxH3Pipeline
    assert base_config.attention.sparse_attention_config is None
    fast, fast_config = resolve("fast")
    assert fast is FastH3Pipeline
    assert not hasattr(fast_config.primary_pretrained_config, "_fasth3_manifest")
    assert fast_config.attention.sparse_attention_config.algorithm == "vsa"


def test_fasth3_rejects_text_encoder_tp_on_one_gpu(tmp_path: Path) -> None:
    _checkpoint(tmp_path, json.dumps({"schema_version": "fasth3-inference-contract-v1"}))
    args = VisualGenArgs(
        model=str(tmp_path), parallel_config=ParallelConfig(text_encoder_tp_size=2)
    )
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path), args=args)
    with pytest.raises(ValueError, match=r"text_encoder_tp_size \(2\) exceeds world_size \(1\)"):
        AutoPipeline.resolve_class(config, str(tmp_path))


def test_fast_checkpoint_requires_a_single_gpu(tmp_path: Path) -> None:
    _checkpoint(tmp_path, '{"schema_version":"fasth3-v2"}')
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    config.visual_gen_mapping = VisualGenMapping(world_size=2, rank=0, ulysses_size=2)
    with pytest.raises(ValueError, match="FastH3 VSA requires a single GPU"):
        AutoPipeline.resolve_class(config, str(tmp_path))


@pytest.mark.parametrize("recipe", ["NVFP4", "FP8_PER_CHANNEL_PER_TOKEN"])
@pytest.mark.parametrize(
    ("family", "tunable"), [("MiniMaxH3ModularPipeline", False), ("WanPipeline", True)]
)
def test_only_other_families_tune_the_linear_quantize(
    tmp_path, monkeypatch, recipe, family, tunable
):
    from tensorrt_llm._torch.modules.linear import FP8RowwiseLinearMethod, NVFP4LinearMethod

    method = NVFP4LinearMethod if recipe == "NVFP4" else FP8RowwiseLinearMethod
    monkeypatch.setattr(method, "use_tunable_quantize", False)
    _checkpoint(tmp_path, family=family)
    (tmp_path / "transformer/config.json").write_text(
        json.dumps({"quantization_config": {"quant_algo": recipe}})
    )
    DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    assert method.use_tunable_quantize is tunable


def test_fast_checkpoint_rejects_reference_workflow_at_load(tmp_path):
    _checkpoint(tmp_path, '{"schema_version":"fasth3-v2"}')
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    config.extra_attrs["workflow"] = "ref2va"
    with pytest.raises(ValueError, match="FastH3 VSA supports text-to-video only"):
        AutoPipeline.resolve_class(config, str(tmp_path))


@pytest.mark.parametrize(
    ("backend", "capability", "cute_available"),
    [
        ("TRTLLM", (9, 0), True),
        ("CUTEDSL", (9, 0), True),
        ("CUTEDSL", (12, 0), True),
        ("CUTEDSL", (10, 0), False),
    ],
)
def test_fast_checkpoint_rejects_unsupported_cuda_backend(
    tmp_path, monkeypatch, backend, capability, cute_available
):
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import block_sparse_attention

    _checkpoint(tmp_path, '{"schema_version":"fasth3-v2"}')
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    config.attention = AttentionConfig(backend=backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(block_sparse_attention, "CUTE_AVAILABLE", cute_available)
    expected_match = (
        r"MiniMax-H3.*TRTLLM.*SM100 or SM103"
        if backend == "TRTLLM"
        else "FastH3 CUTEDSL attention requires"
    )
    with pytest.raises(NotImplementedError, match=expected_match):
        AutoPipeline.resolve_class(config, str(tmp_path))


def test_router_selects_bf16_sm100_u8_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline_registry

    _checkpoint(tmp_path / "base")
    checkpoint = str(tmp_path / "base")
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)
    config.device = "cuda:0"
    config.visual_gen_mapping = VisualGenMapping(world_size=8, rank=0, ulysses_size=8)
    monkeypatch.delenv("TLLM_H3_DISABLE_U8_TARGET", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline_registry, "get_sm_version", lambda: 100)

    assert AutoPipeline.resolve_class(config, checkpoint) is H3BF16SM100U8Pipeline

    # Disable knob cleanly falls back to MiniMaxH3Pipeline for A/B comparison.
    monkeypatch.setenv("TLLM_H3_DISABLE_U8_TARGET", "1")
    assert AutoPipeline.resolve_class(config, checkpoint) is MiniMaxH3Pipeline


@pytest.mark.parametrize(
    ("ulysses_size", "sm", "workflow", "quant_algo"),
    [
        (4, 100, "fl2va", None),
        (1, 100, "fl2va", None),
        (8, 90, "fl2va", None),
        (8, 100, "ref2va", None),
        (8, 100, "fl2va", "NVFP4"),
    ],
)
def test_router_keeps_base_pipeline_outside_bf16_sm100_u8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ulysses_size: int,
    sm: int,
    workflow: str,
    quant_algo: str | None,
):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline_registry

    _checkpoint(tmp_path / "base")
    if quant_algo is not None:
        (tmp_path / "base/transformer/config.json").write_text(
            json.dumps({"quantization_config": {"quant_algo": quant_algo}})
        )
    checkpoint = str(tmp_path / "base")
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)
    config.device = "cuda:0"
    config.extra_attrs["workflow"] = workflow
    config.visual_gen_mapping = VisualGenMapping(
        world_size=ulysses_size, rank=0, ulysses_size=ulysses_size
    )
    monkeypatch.delenv("TLLM_H3_DISABLE_U8_TARGET", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline_registry, "get_sm_version", lambda: sm)

    assert AutoPipeline.resolve_class(config, checkpoint) is MiniMaxH3Pipeline
