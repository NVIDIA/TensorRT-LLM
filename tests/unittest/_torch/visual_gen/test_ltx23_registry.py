# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU registration and workflow routing tests for LTX-2.3."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Importing models applies the pipeline registration decorators.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import (
    LTX2_FORCE_ONE_STAGE_ENV,
    LTX2Pipeline,
)
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23_retake import LTX23RetakePipeline
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23_two_stages import (
    LTX23TwoStagesPipeline,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm.logger import logger

pytestmark = pytest.mark.cpu_only


def test_ltx23_pipeline_is_registered() -> None:
    entry = PIPELINE_REGISTRY["LTX23Pipeline"]
    assert entry.pipeline_cls is LTX23Pipeline
    assert entry.hf_ids == ["Lightricks/LTX-2.3"]


def test_ltx23_retake_is_registered_as_a_workflow_variant() -> None:
    entry = PIPELINE_REGISTRY["LTX23RetakePipeline"]
    assert entry.pipeline_cls is LTX23RetakePipeline
    assert entry.hf_ids == []
    assert entry.defaults == {}
    assert issubclass(LTX23RetakePipeline, LTX23Pipeline)


def test_ltx23_has_a_separate_pipeline_boundary() -> None:
    assert issubclass(LTX23Pipeline, BasePipeline)
    assert not issubclass(LTX23Pipeline, LTX2Pipeline)


@pytest.mark.parametrize("class_name", ["LTX23Pipeline", "LTX23RetakePipeline"])
def test_auto_pipeline_detects_registered_ltx23_class_name(tmp_path: Path, class_name: str) -> None:
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": class_name}), encoding="utf-8"
    )
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == class_name


@pytest.mark.parametrize(
    "extra_attrs, expected",
    [
        ({}, LTX23Pipeline),
        ({"workflow": "generation"}, LTX23Pipeline),
        ({"workflow": "retake"}, LTX23RetakePipeline),
    ],
)
def test_ltx23_routes_workflow_variants(extra_attrs: dict, expected: type) -> None:
    """Keep plain generation and Retake on their registered workflow variants."""
    config = SimpleNamespace(
        extra_attrs=extra_attrs,
        cache_backend=None,
        primary_pretrained_config=SimpleNamespace(_name_or_path=""),
    )
    assert LTX23Pipeline.resolve_variant(config) is expected


def test_ltx23_rejects_unknown_workflow() -> None:
    with pytest.raises(ValueError, match="Unsupported LTX-2.3 workflow"):
        LTX23Pipeline.resolve_variant(SimpleNamespace(extra_attrs={"workflow": "unknown"}))


@pytest.mark.parametrize(
    "cache_backend,force", [("cache_dit", False), ("cache_dit", True), ("teacache", False)]
)
def test_ltx23_cache_rejects_explicit_two_stage_paths(
    monkeypatch: pytest.MonkeyPatch, cache_backend: str, force: bool
) -> None:
    """Never silently ignore an explicit refinement request when caching is enabled."""
    if force:
        monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1")
    else:
        monkeypatch.delenv(LTX2_FORCE_ONE_STAGE_ENV, raising=False)
    config = SimpleNamespace(
        cache_backend=cache_backend,
        extra_attrs={"spatial_upsampler_path": "/upscaler", "distilled_lora_path": "/lora"},
    )
    with pytest.raises(
        ValueError,
        match=rf"two-stage paths cannot be combined with cache_backend='{cache_backend}'",
    ):
        LTX23Pipeline.resolve_variant(config)


@pytest.mark.parametrize("path_key", ["spatial_upsampler_path", "distilled_lora_path"])
def test_ltx23_retake_rejects_two_stage_paths(
    monkeypatch: pytest.MonkeyPatch, path_key: str
) -> None:
    """Either explicitly supplied two-stage component is invalid for retake."""
    monkeypatch.delenv(LTX2_FORCE_ONE_STAGE_ENV, raising=False)
    config = SimpleNamespace(extra_attrs={"workflow": "retake", path_key: "/auxiliary"})
    with pytest.raises(ValueError, match="not supported for retake"):
        LTX23Pipeline.resolve_variant(config)


@pytest.mark.parametrize("force_one_stage", [False, True])
@pytest.mark.parametrize("explicit_paths", [False, True])
def test_ltx23_selects_two_stage_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_one_stage: bool, explicit_paths: bool
) -> None:
    """Only explicit auxiliary paths opt in; directory contents never change routing."""
    monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1" if force_one_stage else "0")
    (tmp_path / "model.safetensors").touch()
    upsampler = tmp_path / (
        "custom-video.safetensors" if explicit_paths else "ltx-2.3-spatial-upscaler-x2.safetensors"
    )
    lora = tmp_path / (
        "custom-adapter.safetensors" if explicit_paths else "ltx-2.3-distilled-lora.safetensors"
    )
    upsampler.touch()
    lora.touch()
    config = SimpleNamespace(
        cache_backend=None,
        extra_attrs=(
            {"spatial_upsampler_path": str(upsampler), "distilled_lora_path": str(lora)}
            if explicit_paths
            else {}
        ),
        primary_pretrained_config=SimpleNamespace(
            _name_or_path=str(tmp_path / "model.safetensors")
        ),
    )
    expected = LTX23TwoStagesPipeline if explicit_paths and not force_one_stage else LTX23Pipeline
    with patch.object(logger, "warning") as warning:
        assert LTX23Pipeline.resolve_variant(config) is expected
    if explicit_paths and force_one_stage:
        warning.assert_called_once()
        message = " ".join(map(str, warning.call_args.args))
        assert LTX2_FORCE_ONE_STAGE_ENV in message
        assert "spatial_upsampler_path" in message and "distilled_lora_path" in message
        assert str(tmp_path) not in message
    else:
        warning.assert_not_called()
    if explicit_paths:
        assert config.extra_attrs["spatial_upsampler_path"] == str(upsampler)
        assert config.extra_attrs["distilled_lora_path"] == str(lora)


def test_ltx23_partial_two_stage_components() -> None:
    """Reject a request that supplies the upsampler without the LoRA."""
    config = SimpleNamespace(
        cache_backend=None,
        extra_attrs={"spatial_upsampler_path": "upscaler.safetensors"},
    )
    with pytest.raises(ValueError, match="requires both"):
        LTX23Pipeline.resolve_variant(config)
