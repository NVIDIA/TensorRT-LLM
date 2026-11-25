# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import click

from .config import load_yaml_mapping
from .qwen_image_bench import QwenImageBenchEvaluator, QwenImageBenchEvaluatorArgs

if TYPE_CHECKING:
    from .lpips import LPIPSNet
    from .pixel_metrics import PixelMetric


_FORBIDDEN_EVALUATOR_CONFIG_KEYS = ("model", "type", "backend")


def _is_qwen_image_bench_checkpoint(evaluator_model: str) -> bool:
    model_name = Path(evaluator_model).name.replace("_", "-").lower()
    return "qwen-image-bench" in model_name


def _resolve_evaluator(evaluator_model: str):
    if _is_qwen_image_bench_checkpoint(evaluator_model):
        return QwenImageBenchEvaluator, QwenImageBenchEvaluatorArgs
    raise click.BadParameter(
        "Unsupported image evaluator checkpoint. Currently supported: "
        "Qwen Image Bench via --evaluator <qwen-image-bench path>.",
        param_hint="--evaluator",
    )


def build_image_evaluator(evaluator_model: str, evaluator_options: str | None):
    config = load_yaml_mapping(evaluator_options, param_hint="--evaluator-options")
    forbidden = sorted(set(config) & set(_FORBIDDEN_EVALUATOR_CONFIG_KEYS))
    if forbidden:
        raise click.BadParameter(
            "Do not set model, type, or backend in --evaluator-options. "
            f"Use --evaluator for the checkpoint path; unsupported keys: {forbidden}",
            param_hint="--evaluator-options",
        )

    evaluator_cls, args_cls = _resolve_evaluator(evaluator_model)
    arg_names = {field.name for field in fields(args_cls)}
    unknown = sorted(set(config) - arg_names)
    if unknown:
        raise click.BadParameter(
            f"Unknown Qwen Image Bench evaluator options: {unknown}",
            param_hint="--evaluator-options",
        )

    evaluator_args = replace(args_cls(), **{key: config[key] for key in config})
    return evaluator_cls(evaluator_model, evaluator_args)


class VideoEvaluator(Protocol):
    def evaluate(self, prompt_id: str, prompt: str, video: Path) -> dict[str, float]: ...

    def close(self) -> None: ...


class LPIPSVideoEvaluator:
    """Mean framewise LPIPS with bounded device memory and strict frame pairing."""

    def __init__(self, references: dict[str, Path], net: LPIPSNet, device: str) -> None:
        from .lpips import make_lpips_model

        self.references = references
        self.device = device
        self.model = make_lpips_model(net, device)

    def evaluate(self, prompt_id: str, prompt: str, video: Path) -> dict[str, float]:
        from .lpips import score_video_files

        return {
            "lpips": score_video_files(
                self.model, video, self.references[prompt_id], self.device, strict_pairing=True
            )
        }

    def close(self) -> None:
        del self.model


class PixelVideoEvaluator:
    """Mean framewise PSNR or SSIM over strictly paired decoded RGB frames."""

    def __init__(self, references: dict[str, Path], metric: PixelMetric) -> None:
        self.references = references
        self.metric = metric

    def evaluate(self, prompt_id: str, prompt: str, video: Path) -> dict[str, float]:
        from .lpips import score_paired_video_frames
        from .pixel_metrics import score_frame

        return {
            self.metric: score_paired_video_frames(
                video,
                self.references[prompt_id],
                lambda frame, baseline: score_frame(frame, baseline, self.metric),
                self.metric.upper(),
            )
        }

    def close(self) -> None:
        pass


def resolve_video_directory(value: str, base_dir: Path, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise click.BadParameter(f"{name} must be a non-empty directory path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    if not path.is_dir():
        raise click.BadParameter(f"{name} is not an existing directory: {path}")
    return path.resolve()


def ordered_video_paths(directory: Path, count: int, suffix: str = ".mp4") -> list[Path]:
    """Resolve zero-padded artifact filenames in prompt order, starting at 0000."""
    paths = [directory / f"{index:04d}{suffix}" for index in range(count)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise click.BadParameter(f"Missing videos in {directory}: {', '.join(missing)}")
    return paths


def validate_video_evaluator_options(name: str, config: dict) -> None:
    if name not in ("lpips", "psnr", "ssim", "rmse"):
        raise click.BadParameter(
            "Supported video evaluators: lpips, psnr, ssim, rmse", param_hint="--evaluator"
        )
    allowed = {"reference_dir", "net", "device"} if name == "lpips" else {"reference_dir"}
    unknown = set(config) - allowed
    if unknown:
        raise click.BadParameter(f"Unknown {name.upper()} options: {sorted(unknown)}")
    if name == "lpips":
        net = config.get("net", "alex")
        device = config.get("device", "cpu")
        if net not in ("alex", "vgg", "squeeze"):
            raise click.BadParameter("net must be alex, vgg, or squeeze")
        if not isinstance(device, str) or not device:
            raise click.BadParameter("device must be a non-empty torch device string")


def build_video_evaluator(
    name: str,
    config: dict,
    base_dir: Path,
    prompt_ids: list[str],
    *,
    output_paths: list[Path] | None = None,
) -> VideoEvaluator:
    validate_video_evaluator_options(name, config)
    if len(set(prompt_ids)) != len(prompt_ids):
        raise click.BadParameter("Prompt IDs must be unique", param_hint="--prompts")
    directory = resolve_video_directory(config.get("reference_dir"), base_dir, "reference_dir")
    paths = ordered_video_paths(
        directory, len(prompt_ids), ".safetensors" if name == "rmse" else ".mp4"
    )
    if output_paths is not None:
        resolved_references = {path.resolve() for path in paths}
        reference_files = {(path.stat().st_dev, path.stat().st_ino) for path in paths}
        for path in output_paths:
            aliases_reference = path.resolve() in resolved_references
            if path.exists():
                stat = path.stat()
                aliases_reference |= (stat.st_dev, stat.st_ino) in reference_files
            if aliases_reference:
                raise click.BadParameter(
                    f"Generated output would overwrite a reference video: {path}",
                    param_hint="--output-dir",
                )
    if name in ("psnr", "ssim"):
        return PixelVideoEvaluator(dict(zip(prompt_ids, paths, strict=True)), name)
    if name == "rmse":
        from .rmse import LatentRMSEEvaluator

        return LatentRMSEEvaluator(dict(zip(prompt_ids, paths, strict=True)))
    net = config.get("net", "alex")
    device = config.get("device", "cpu")
    return LPIPSVideoEvaluator(dict(zip(prompt_ids, paths, strict=True)), net, device)
