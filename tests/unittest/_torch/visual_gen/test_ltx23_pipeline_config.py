# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU pipeline configuration tests for LTX-2.3 generation and retake."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from safetensors.torch import save_file

# Importing models applies the pipeline registration decorators.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import (
    LTX2_FORCE_ONE_STAGE_ENV,
    LTX2Pipeline,
)
from tensorrt_llm._torch.visual_gen.models.ltx23.checkpoint import LTX23_MODEL_ID
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23_retake import LTX23RetakePipeline
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23_two_stages import (
    LTX23TwoStagesPipeline,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import AutoPipeline
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import VisualGenArgs

pytestmark = pytest.mark.cpu_only


def test_ltx23_rejects_runtime_lora_with_cache_dit(ltx23_checkpoint: str, tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.safetensors"
    save_file({}, str(adapter))
    args = VisualGenArgs(
        model=ltx23_checkpoint,
        cache_config={"cache_backend": "cache_dit"},
        runtime_lora_config={"path": str(adapter)},
    )
    config = DiffusionPipelineConfig.from_pretrained(ltx23_checkpoint, args=args, device="cpu")
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        with pytest.raises(NotImplementedError, match="Cache-DiT does not support runtime LoRA"):
            LTX23Pipeline(config)
        initialize.assert_not_called()


@pytest.mark.parametrize("key", ["spatial_upsampler_path", "distilled_lora_path"])
@pytest.mark.parametrize(
    "reason, error, message",
    [
        ("missing", FileNotFoundError, "path does not exist"),
        ("empty_directory", ValueError, "no safetensors files"),
    ],
)
def test_ltx23_auxiliary_paths_fail_before_model_initialization(
    tmp_path: Path, key: str, reason: str, error: type[Exception], message: str
) -> None:
    auxiliary = {}
    for name in ("spatial_upsampler_path", "distilled_lora_path"):
        path = tmp_path / f"{name}.safetensors"
        save_file({}, str(path))
        auxiliary[name] = str(path)
    invalid = tmp_path / reason
    if reason == "empty_directory":
        invalid.mkdir()
    auxiliary[key] = str(invalid)
    config = DiffusionPipelineConfig(extra_attrs=auxiliary)
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        with pytest.raises(error, match=rf"pipeline_config\.{key}: {message}"):
            LTX23TwoStagesPipeline(config)
        initialize.assert_not_called()


@pytest.fixture
def ltx23_checkpoint(tmp_path: Path) -> str:
    """Write only the native metadata needed for detection and configuration."""
    checkpoint = tmp_path / "ltx-2.3-22b-dev.safetensors"
    native_config = {
        "transformer": {
            "_name_or_path": "original/training/checkpoint",
            "cross_attention_adaln": True,
            "caption_proj_before_connector": True,
            "caption_projection_first_linear": False,
            "caption_projection_second_linear": False,
            "caption_proj_input_norm": False,
        },
        "vae": {},
    }
    save_file({}, str(checkpoint), metadata={"config": json.dumps(native_config)})
    return str(checkpoint)


def test_ltx23_teacache_requires_coefficients(ltx23_checkpoint: str) -> None:
    args = VisualGenArgs(model=ltx23_checkpoint, cache_config={"cache_backend": "teacache"})
    config = DiffusionPipelineConfig.from_pretrained(ltx23_checkpoint, args=args, device="cpu")
    assert config.teacache is not None
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        with pytest.raises(ValueError, match=r"cache_config\.coefficients"):
            LTX23Pipeline(config)
        config.teacache.coefficients = []
        with pytest.raises(ValueError, match=r"cache_config\.coefficients"):
            LTX23Pipeline(config)
        initialize.assert_not_called()

        config.teacache.coefficients = [0.0]
        pipeline = LTX23Pipeline(config)
        initialize.assert_called_once_with(config)
        pipeline.pipeline_config = config
    with (
        patch.object(BasePipeline, "post_load_weights"),
        patch(
            "tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23.register_extractor"
        ) as register,
    ):
        pipeline.post_load_weights()
        register.assert_called_once()
        assert register.call_args.args[0] == "LTX23Model"


def test_ltx23_pipeline_config_defaults(ltx23_checkpoint: str) -> None:
    """Expose unset auxiliary paths without modifying the caller's pipeline config."""
    args = VisualGenArgs(model=ltx23_checkpoint)
    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(ltx23_checkpoint)

    assert AutoPipeline._detect_from_checkpoint(ltx23_checkpoint) == "LTX23Pipeline"
    assert resolved == {
        "workflow": "generation",
        "text_encoder_path": "google/gemma-3-12b-it-qat-q4_0-unquantized",
        "spatial_upsampler_path": None,
        "distilled_lora_path": None,
    }
    assert args.pipeline_config == {}


def test_ltx23_pipeline_config_user_overrides(ltx23_checkpoint: str) -> None:
    """Retain supplied workflow/text-encoder options alongside auxiliary defaults."""
    overrides = {"workflow": "retake", "text_encoder_path": "/local/gemma"}
    args = VisualGenArgs(model=ltx23_checkpoint, pipeline_config=overrides)

    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(ltx23_checkpoint)
    assert resolved == {
        **overrides,
        "spatial_upsampler_path": None,
        "distilled_lora_path": None,
    }


def test_ltx23_two_stage_manifest_uses_native_family_schema(
    tmp_path: Path, ltx23_checkpoint: str
) -> None:
    manifest = json.dumps({"_class_name": "LTX23TwoStagesPipeline"})
    (tmp_path / "model_index.json").write_text(manifest, encoding="utf-8")
    model = str(Path(ltx23_checkpoint).parent)
    assert AutoPipeline._detect_from_checkpoint(model) == "LTX23Pipeline"
    paths = {"distilled_lora_path": "/lora", "spatial_upsampler_path": "/upsampler"}
    options = {"workflow": "generation", "text_encoder_path": "/gemma"}
    for auxiliary, expected in [({}, LTX23Pipeline), (paths, LTX23TwoStagesPipeline)]:
        args = VisualGenArgs(model=model, pipeline_config={**options, **auxiliary})
        resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(model)
        assert resolved.items() >= args.pipeline_config.items()
        config = DiffusionPipelineConfig(extra_attrs=resolved)
        assert LTX23Pipeline.resolve_variant(config) is expected
    args = VisualGenArgs(model=model, pipeline_config={"unknown_option": True})
    with pytest.raises(ValueError, match="unknown_option"):
        PipelineLoader(args, device="cpu")._resolve_pipeline_config(model)

    empty = tmp_path / "manifest_only"
    empty.mkdir()
    (empty / "model_index.json").write_text(manifest, encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot detect pipeline type"):
        AutoPipeline._detect_from_checkpoint(str(empty))


@pytest.mark.parametrize("layout", ["bare", "absolute", "relative", "sharded"])
def test_ltx23_explicit_auxiliary_config_selects_two_stage(
    ltx23_checkpoint: str, tmp_path: Path, layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1")
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    upsampler = tmp_path / "up.safetensors"
    lora = tmp_path / "a-lora.safetensors"
    save_file({}, str(upsampler))
    save_file({}, str(lora), metadata={"config": '{"rank": 4}'})
    if layout == "relative":
        (workdir / "subdir").mkdir()
        save_file({}, str(workdir / "up.safetensors"))
        save_file({}, str(workdir / "subdir" / "lora.safetensors"))
        paths = ("./up.safetensors", "subdir/lora.safetensors")
    elif layout == "sharded":
        (workdir / "shards").mkdir()
        save_file({}, str(workdir / "shards" / "weights-00001-of-00001.safetensors"))
        paths = ("shards", str(lora))
    elif layout == "absolute":
        paths = (str(upsampler), str(lora))
    else:
        paths = (upsampler.name, lora.name)
    auxiliary = {"spatial_upsampler_path": paths[0], "distilled_lora_path": paths[1]}
    model = ltx23_checkpoint if layout == "sharded" else str(tmp_path)
    args = VisualGenArgs(model=model, pipeline_config=auxiliary)
    loader = PipelineLoader(args, device="cpu")
    checkpoint = loader._resolve_checkpoint_dir(model)
    assert checkpoint == ltx23_checkpoint
    resolved = loader._resolve_pipeline_config(checkpoint)
    config = DiffusionPipelineConfig.from_pretrained(
        checkpoint, args=args, pipeline_config=resolved, device="cpu"
    )
    with patch.object(logger, "warning") as warning:
        assert AutoPipeline.resolve_class(config, checkpoint) is LTX23TwoStagesPipeline
        warning.assert_not_called()
    for key, name in auxiliary.items():
        assert config.extra_attrs[key] == (str(tmp_path / name) if layout == "bare" else name)
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        LTX23TwoStagesPipeline(config)
        initialize.assert_called_once_with(config)
    assert args.pipeline_config == auxiliary


def test_ltx23_directory_ignores_auxiliary_files(ltx23_checkpoint: str, tmp_path: Path) -> None:
    """Find the native config without implicitly enabling two-stage generation."""
    save_file({}, str(tmp_path / "a-lora.safetensors"))
    save_file({}, str(tmp_path / "b.safetensors"), metadata={"config": '{"transformer": {}}'})
    save_file({}, str(tmp_path / "c.safetensors"), metadata={"config": "invalid"})
    save_file({}, str(tmp_path / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"))
    save_file({}, str(tmp_path / "ltx-2.3-22b-distilled-lora-384-1.1.safetensors"))
    model = str(tmp_path)
    loader = PipelineLoader(VisualGenArgs(model=model), device="cpu")
    assert loader._resolve_checkpoint_dir(model) == ltx23_checkpoint
    config = DiffusionPipelineConfig.from_pretrained(model, device="cpu")
    assert config.primary_pretrained_config.cross_attention_adaln is True
    assert AutoPipeline.resolve_class(config, model) is LTX23Pipeline
    retake = tmp_path / "ltx-2.3-22b-distilled-1.1.safetensors"
    retake.write_bytes(Path(ltx23_checkpoint).read_bytes())
    loader.args.pipeline_config = {"workflow": "retake"}
    assert loader._resolve_checkpoint_dir(model) == str(retake)
    assert loader._resolve_checkpoint_dir(ltx23_checkpoint) == ltx23_checkpoint


@pytest.mark.parametrize(
    "qmeta", ['{"layers": [{"format": "float8_e4m3fn"}]}', "[]"], ids=["layers", "root"]
)
def test_ltx23_rejects_invalid_quantization_metadata(tmp_path: Path, qmeta: str) -> None:
    """Reject the selected checkpoint instead of loading the next valid model."""
    config = '{"transformer": {}, "vae": {}}'
    checkpoint = tmp_path / "a.safetensors"
    save_file({}, str(checkpoint), metadata={"config": config, "_quantization_metadata": qmeta})
    save_file({}, str(tmp_path / "b.safetensors"), metadata={"config": config})

    for path in (checkpoint, tmp_path):
        with pytest.raises(ValueError, match="Config not found at"):
            DiffusionPipelineConfig.from_pretrained(str(path), device="cpu")


def test_ltx23_directory_requires_native_metadata(tmp_path: Path) -> None:
    """A matching filename does not identify a different model as LTX-2.3."""
    save_file({}, str(tmp_path / "a.safetensors"))
    dev = str(tmp_path / "ltx-2.3-22b-dev.safetensors")
    save_file({}, dev, metadata={"config": '{"rank": 4}'})
    args = VisualGenArgs(
        model=str(tmp_path),
        pipeline_config={
            "spatial_upsampler_path": "up.safetensors",
            "distilled_lora_path": "a.safetensors",
        },
    )
    loader = PipelineLoader(args, device="cpu")
    with pytest.raises(ValueError, match="Cannot detect pipeline type"):
        AutoPipeline._detect_from_checkpoint(str(tmp_path))
    assert loader._resolve_checkpoint_dir(str(tmp_path)) == str(tmp_path)
    save_file({}, dev, metadata={"config": '{"transformer": {}, "vae": {}}'})
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "LTX2Pipeline"
    assert loader._resolve_checkpoint_dir(str(tmp_path)) == str(tmp_path)


def test_ltx23_hub_uses_one_offline_snapshot(
    ltx23_checkpoint: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an explicit two-stage request adds exact auxiliary files to the same revision."""
    monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1")
    dev = Path(ltx23_checkpoint).name
    auxiliary = {
        "spatial_upsampler_path": "up.safetensors",
        "distilled_lora_path": "lora.safetensors",
    }
    args = VisualGenArgs(model=LTX23_MODEL_ID, revision="pinned", pipeline_config=auxiliary)
    loader = PipelineLoader(args, device="cpu")
    with (
        patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
        patch("tensorrt_llm.llmapi.utils.get_file_lock"),
        patch("tensorrt_llm.llmapi.utils.snapshot_download", return_value=tmp_path) as download,
    ):
        checkpoint = loader._resolve_checkpoint_dir(LTX23_MODEL_ID)
        download.assert_called_once()
        assert download.call_args.args == (LTX23_MODEL_ID,)
        assert download.call_args.kwargs["revision"] == "pinned"
        assert download.call_args.kwargs["local_files_only"] is True
        assert download.call_args.kwargs["allow_patterns"] == [dev, *auxiliary.values()]
        resolved = loader._resolve_pipeline_config(checkpoint)
        config = DiffusionPipelineConfig(extra_attrs=resolved)
        assert AutoPipeline.resolve_class(config, checkpoint) is LTX23TwoStagesPipeline
        for key, name in auxiliary.items():
            assert config.extra_attrs[key] == str(tmp_path / name)
        assert args.pipeline_config == auxiliary

        # A partial offline snapshot must not fall back to the working directory.
        workdir = tmp_path / "work"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        for name in auxiliary.values():
            save_file({}, name)
        with pytest.raises(FileNotFoundError, match="spatial_upsampler_path: path does not exist"):
            LTX23TwoStagesPipeline(config)
        args.pipeline_config = {**auxiliary, "spatial_upsampler_path": "./up.safetensors"}
        loader._resolve_checkpoint_dir(LTX23_MODEL_ID)
        assert download.call_args.kwargs["allow_patterns"] == [dev, "lora.safetensors"]
        args.pipeline_config = {}
        loader._resolve_checkpoint_dir(LTX23_MODEL_ID)
        assert download.call_args.kwargs["allow_patterns"] == [dev]
        args.pipeline_config = {**auxiliary, "distilled_lora_path": "*.safetensors"}
        with pytest.raises(ValueError, match="distilled_lora_path: expected an exact filename"):
            loader._resolve_checkpoint_dir(LTX23_MODEL_ID)
        assert download.call_count == 3


@pytest.mark.parametrize(
    "backend, overrides, message",
    [
        (None, {"workflow": "retake"}, "not supported for retake"),
        (None, {"distilled_lora_path": None}, "requires both"),
        ("cache_dit", {}, "cannot be combined"),
        ("teacache", {}, "cannot be combined"),
    ],
)
def test_ltx23_invalid_two_stage_request_skips_hub(
    backend: str | None, overrides: dict, message: str
) -> None:
    args = VisualGenArgs(
        model=LTX23_MODEL_ID,
        cache_config={"cache_backend": backend} if backend else None,
        pipeline_config={
            "spatial_upsampler_path": "up.safetensors",
            "distilled_lora_path": "lora.safetensors",
            **overrides,
        },
    )
    with patch(
        "tensorrt_llm._torch.visual_gen.models.ltx23.checkpoint.download_hf_partial"
    ) as download:
        with pytest.raises(ValueError, match=message):
            PipelineLoader(args, device="cpu")._resolve_checkpoint_dir(LTX23_MODEL_ID)
        download.assert_not_called()


@pytest.mark.parametrize(
    "key, value",
    [
        ("unknown_option", True),
        # Registered by MiniMax-H3 only.
        ("ulysses_peer_write", False),
    ],
)
def test_ltx23_pipeline_config_rejects_unknown_keys(
    ltx23_checkpoint: str, key: str, value: object
) -> None:
    args = VisualGenArgs(model=ltx23_checkpoint, pipeline_config={key: value})
    with pytest.raises(
        ValueError, match=rf"Unknown pipeline_config keys for LTX23Pipeline .*\['{key}'\]"
    ):
        PipelineLoader(args, device="cpu")._resolve_pipeline_config(ltx23_checkpoint)


@pytest.mark.parametrize(
    "workflow, expected", [("generation", LTX23Pipeline), ("retake", LTX23RetakePipeline)]
)
def test_ltx23_config_preserves_resolved_options(
    ltx23_checkpoint: str, workflow: str, expected: type
) -> None:
    args = VisualGenArgs(
        model=ltx23_checkpoint,
        pipeline_config={"workflow": workflow},
        attention_config={"backend": "VANILLA"},
    )
    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(ltx23_checkpoint)
    config = DiffusionPipelineConfig.from_pretrained(
        ltx23_checkpoint, args=args, pipeline_config=resolved, device="cpu"
    )

    assert config.extra_attrs["workflow"] == workflow
    assert config.extra_attrs["text_encoder_path"] == resolved["text_encoder_path"]
    assert (
        config.extra_attrs["monolithic_safetensors_config"]["transformer"]["cross_attention_adaln"]
        is True
    )
    assert LTX23Pipeline.resolve_variant(config) is expected


def test_ltx23_config_rejects_unknown_workflow(ltx23_checkpoint: str) -> None:
    args = VisualGenArgs(model=ltx23_checkpoint, pipeline_config={"workflow": "unknown"})
    with pytest.raises(ValueError, match="LTX-2.3 workflow must be"):
        DiffusionPipelineConfig.from_pretrained(ltx23_checkpoint, args=args, device="cpu")


@pytest.mark.parametrize("pipeline_class", [LTX23Pipeline, LTX23RetakePipeline])
@pytest.mark.parametrize("cfg_size", [1, 2])
def test_ltx23_config_requires_cfg_size_one(
    ltx23_checkpoint: str, pipeline_class: type, cfg_size: int
) -> None:
    """Reject CFG parallelism before initializing components; keep cfg_size=1 valid."""
    args = VisualGenArgs(model=ltx23_checkpoint, parallel_config={"cfg_size": cfg_size})
    config = DiffusionPipelineConfig.from_pretrained(ltx23_checkpoint, args=args, device="cpu")
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        if cfg_size == 1:
            pipeline_class(config)
            initialize.assert_called_once_with(config)
        else:
            with pytest.raises(NotImplementedError, match=r"requires parallel\.cfg_size=1"):
                pipeline_class(config)
            initialize.assert_not_called()


@pytest.mark.parametrize("pipeline_class", [LTX2Pipeline, LTX23Pipeline])
@pytest.mark.parametrize(
    "cache_options",
    [
        pytest.param({}, id="default-warmup"),
        pytest.param({"max_warmup_steps": 2}, id="dynamic"),
        pytest.param({"max_warmup_steps": 2, "residual_diff_threshold": 1.0}, id="threshold-one"),
        pytest.param({"max_warmup_steps": 2, "enable_separate_cfg": True}, id="separate-cfg"),
    ],
)
def test_ltx_rejects_cache_dit_with_cuda_graphs(
    pipeline_class: type[BasePipeline], cache_options: dict
) -> None:
    """Reject all Cache-DiT policies before loading the transformer."""
    config = DiffusionPipelineConfig.model_validate(
        {
            "cache": {"cache_backend": "cache_dit", **cache_options},
            "cuda_graph": {"enable": True},
        }
    )
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        with pytest.raises(ValueError, match=r"Cache-DiT.*cuda_graph_config\.enable.*cache_config"):
            pipeline_class(config)
        initialize.assert_not_called()


@pytest.mark.parametrize("pipeline_class", [LTX2Pipeline, LTX23Pipeline])
@pytest.mark.parametrize(
    "options", [{"cache": {"cache_backend": "cache_dit"}}, {"cuda_graph": {"enable": True}}]
)
def test_ltx_accepts_cache_dit_or_cuda_graphs(
    pipeline_class: type[BasePipeline], options: dict
) -> None:
    config = DiffusionPipelineConfig.model_validate(options)
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        pipeline_class(config)
        initialize.assert_called_once_with(config)


@pytest.mark.parametrize(
    "overrides, error, message",
    [
        ({"extra_attrs": {"workflow": "retake"}}, ValueError, "generation only"),
        ({"quant_config": {"quant_algo": "W8A16"}}, NotImplementedError, "BF16, FP8, or NVFP4"),
        ({"cache": {"cache_backend": "cache_dit"}}, NotImplementedError, "cache acceleration"),
        ({"runtime_lora": {"path": "adapter.safetensors"}}, NotImplementedError, "runtime LoRA"),
        ({"cpu_offload_config": {"enable": True}}, NotImplementedError, "CPU offloading"),
    ],
)
def test_ltx23_two_stage_rejects_unsupported_options(
    ltx23_checkpoint: str, overrides: dict, error: type[Exception], message: str
) -> None:
    """Check the constructor directly, independently of automatic pipeline selection."""
    config = DiffusionPipelineConfig.model_validate(overrides)
    config.extra_attrs.update(
        spatial_upsampler_path=ltx23_checkpoint, distilled_lora_path=ltx23_checkpoint
    )
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        with pytest.raises(error, match=message):
            LTX23TwoStagesPipeline(config)
        initialize.assert_not_called()


def test_ltx23_two_stage_accepts_nvfp4(ltx23_checkpoint: str, tmp_path: Path) -> None:
    """Accept NVFP4 in the constructor without executing quantization."""
    upsampler, lora = tmp_path / "upscaler.safetensors", tmp_path / "lora.safetensors"
    save_file({}, str(upsampler))
    save_file({}, str(lora))
    args = VisualGenArgs(
        model=ltx23_checkpoint,
        quant_config={"quant_algo": "NVFP4", "dynamic": True},
        pipeline_config={
            "spatial_upsampler_path": str(upsampler),
            "distilled_lora_path": str(lora),
        },
    )
    config = DiffusionPipelineConfig.from_pretrained(ltx23_checkpoint, args=args, device="cpu")
    with patch.object(BasePipeline, "__init__", return_value=None) as initialize:
        LTX23TwoStagesPipeline(config)
        initialize.assert_called_once_with(config)


@pytest.mark.parametrize(
    "recipe, workflow, quant_algo",
    [
        ("ltx23-t2v-bf16-1gpu.yaml", "generation", None),
        ("ltx23-t2v-fp8-1gpu.yaml", "generation", "FP8_BLOCK_SCALES"),
        ("ltx23-t2v-fp4-1gpu.yaml", "generation", "NVFP4"),
        ("ltx23-t2v-two-stage-bf16-1gpu.yaml", "generation", None),
        ("ltx23-t2v-two-stage-bf16-2gpu.yaml", "generation", None),
        ("ltx23-t2v-two-stage-fp8-1gpu.yaml", "generation", "FP8_BLOCK_SCALES"),
        ("ltx23-t2v-two-stage-fp4-1gpu.yaml", "generation", "NVFP4"),
        ("ltx23-retake-bf16-1gpu.yaml", "retake", None),
        ("ltx23-t2v-bf16-2gpu.yaml", "generation", None),
        ("ltx23-retake-bf16-2gpu.yaml", "retake", None),
        ("ltx23-retake-fp8-1gpu.yaml", "retake", "FP8_BLOCK_SCALES"),
        ("ltx23-retake-fp4-1gpu.yaml", "retake", "NVFP4"),
    ],
)
def test_ltx23_example_recipe_config(
    ltx23_checkpoint: str,
    recipe: str,
    workflow: str,
    quant_algo: str | None,
) -> None:
    config_dir = Path(__file__).resolve().parents[4] / "examples" / "visual_gen" / "configs"
    args = VisualGenArgs.from_yaml(config_dir / recipe, model=ltx23_checkpoint)
    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(ltx23_checkpoint)

    assert resolved["workflow"] == workflow
    if isinstance(args.quant_config, dict):
        assert args.quant_config["quant_algo"] == quant_algo
        assert args.quant_config["dynamic"] is True
    else:
        assert args.quant_config.quant_algo == quant_algo
    assert args.torch_compile_config.enable is True
    assert args.cuda_graph_config.enable is True
    if recipe.endswith("2gpu.yaml"):
        assert args.parallel_config.cfg_size == 1
        assert args.parallel_config.ulysses_size == 2
        assert args.parallel_config.parallel_vae_size == 2
        assert args.attention_config.backend == "VANILLA"
    two_stage = "two-stage" in recipe
    if quant_algo is not None and not two_stage:
        assert args.attention_config.backend == "FLASHINFER"
        expected_qk = "nvfp4" if quant_algo == "NVFP4" else "mxfp8"
        assert args.attention_config.quant_attention_config.qk_dtype == expected_qk
        assert args.attention_config.quant_attention_config.v_dtype == "fp8"
    if workflow == "retake":
        assert args.pipeline_config == {"workflow": "retake"}
    config = DiffusionPipelineConfig.from_pretrained(
        ltx23_checkpoint, args=args, pipeline_config=resolved, device="cpu"
    )
    assert config.quant_config.quant_algo == quant_algo
    assert config.dynamic_weight_quant is (quant_algo is not None)
    assert config.extra_attrs["workflow"] == workflow
    if two_stage:
        assert args.attention_config.backend == "VANILLA"
        assert args.attention_config.quant_attention_config is None
        if quant_algo is not None:
            excluded = config.quant_config.is_module_excluded_from_quantization
            assert excluded("transformer_blocks.10.attn1.qkv_proj")
            assert not excluded("transformer_blocks.10.audio_attn2.to_q")
        assert AutoPipeline.resolve_class(config, ltx23_checkpoint) is LTX23TwoStagesPipeline
        for key in ("spatial_upsampler_path", "distilled_lora_path"):
            assert config.extra_attrs[key] == str(
                Path(ltx23_checkpoint).parent / args.pipeline_config[key]
            )
    elif workflow == "retake":
        assert LTX23Pipeline.resolve_variant(config) is LTX23RetakePipeline
        assert (
            config.attention.quant_attention_config == args.attention_config.quant_attention_config
        )
    else:
        assert LTX23Pipeline.resolve_variant(config) is LTX23Pipeline


@pytest.mark.parametrize("mode", ["block", "step"])
def test_attention_quant_ignore_scope(mode: str) -> None:
    import torch
    from test_common.visual_gen_quantization import (
        ToyAttentionBackend,
        assert_quantization_routes,
        observe_quantization_paths,
    )

    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import TransformerConfig
    from tensorrt_llm._torch.visual_gen.models.ltx23.transformer_ltx23 import LTX23TransformerBlock
    from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig

    config = DiffusionModelConfig(
        attention=AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                ignore=["transformer_blocks.0.attn1"] if mode == "block" else [],
                ignore_steps=[1] if mode == "step" else [],
            ),
        ),
        attention_metadata_state={},
    )
    with patch(
        "tensorrt_llm._torch.visual_gen.attention.backends.utils.get_visual_gen_attention_backend",
        return_value=ToyAttentionBackend,
    ):
        block = LTX23TransformerBlock(
            0,
            video=TransformerConfig(128, 1, 128, 64),
            audio=TransformerConfig(64, 1, 64, 64),
            config=config,
        )
    names = (
        "attn1",
        "attn2",
        "audio_attn1",
        "audio_attn2",
        "audio_to_video_attn",
        "video_to_audio_attn",
    )
    with observe_quantization_paths(block) as trace:
        for step in range(2):
            trace.step = step
            config.attention_metadata_state["attention_quant_ignored"] = (
                mode == "step" and step == 1
            )
            for name in names:
                attention = getattr(block, name)
                values = torch.randn(1, 8, 1, attention.head_dim, dtype=torch.bfloat16)
                attention.attn(values, values, values)
    assert_quantization_routes(
        trace,
        {
            (step, name, "attention"): "quantized"
            if mode == "step" and name == "attn1" and step == 0
            else "bf16"
            for step in range(2)
            for name in names
        },
    )
