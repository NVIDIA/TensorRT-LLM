# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import TYPE_CHECKING, Any

import click

from .config import (
    load_generator_config,
    load_prompt_records,
    load_yaml_mapping,
    split_generator_config,
)
from .evaluators import (
    VIDEO_EVALUATORS,
    build_video_evaluator,
    ordered_artifact_paths,
    resolve_video_directory,
    validate_video_evaluator_options,
)
from .generators import VisualGenGeneratorBackend, build_visual_generator, validate_generator_config
from .image_generation_eval import _close_runtime

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen import VisualGenParams


def _validate_rmse_dimensions(config: dict[str, Any], param_hint: str) -> None:
    _, params = split_generator_config(config)
    for name in ("height", "width"):
        value = params.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise click.BadParameter(
                f"RMSE generation requires an explicit positive integer generation_params.{name}; "
                "automatic canvas selection is not supported for latent metadata.",
                param_hint=param_hint,
            )


def _prepare_params(params: VisualGenParams, evaluator: str) -> None:
    VIDEO_EVALUATORS[evaluator].artifact.prepare(params)


def _generate_artifact(
    generator: VisualGenGeneratorBackend,
    params: VisualGenParams,
    prompt: str,
    path: Path,
    evaluator: str,
) -> None:
    generated = generator.generate(inputs=[prompt], params=params)
    if len(generated) != 1:
        raise ValueError("Expected one generated artifact per prompt")
    item = generated[0]
    if item.error or item.video is None:
        raise ValueError(item.error or "Generator returned no video or latent tensor")
    VIDEO_EVALUATORS[evaluator].artifact.save(item, path, params)


def _generate_references(
    model: str, config: dict, evaluator: str, ids: list[str], prompts: list[str], paths: list[Path]
) -> dict:
    generator, params = build_visual_generator(model, config)
    try:
        _prepare_params(params, evaluator)
        for index, (prompt_id, prompt, path) in enumerate(zip(ids, prompts, paths, strict=True)):
            try:
                _generate_artifact(generator, params, prompt, path, evaluator)
            except (ValueError, RuntimeError, OSError) as exc:
                raise click.ClickException(
                    f"Reference prompt index {index} (id={prompt_id!r}): {exc}"
                ) from exc
        return params.model_dump(mode="json", exclude_none=True)
    finally:
        _close_runtime(generator)


class VideoGenerationEval:
    @click.command("video_generation_eval")
    @click.option(
        "--visual_gen_args",
        "--config",
        type=click.Path(exists=True, dir_okay=False),
        help="Generator YAML containing VisualGen args and generation_params.",
    )
    @click.option(
        "--reference-config",
        type=click.Path(exists=True, dir_okay=False),
        help="Generate references with this VisualGen YAML; optional model defaults to --model.",
    )
    @click.option(
        "--artifacts-dir",
        type=click.Path(file_okay=False),
        help=(
            "Retain both generations in a new subdirectory here; otherwise use temporary storage. "
            "Requires --reference-config."
        ),
    )
    @click.option(
        "--evaluator",
        type=click.Choice(list(VIDEO_EVALUATORS)),
        default="lpips",
        show_default=True,
        help="Video scoring metric.",
    )
    @click.option(
        "--evaluator-options",
        type=click.Path(exists=True, dir_okay=False),
        help=(
            "Metric options YAML; required unless --reference-config is supplied. "
            "For existing references, requires reference_dir and optionally generated_dir. "
            "Files use prompt order "
            "(0000.mp4 for decoded-video metrics, 0000.safetensors for latent RMSE)."
        ),
    )
    @click.option(
        "--prompts",
        required=True,
        type=click.Path(exists=True, dir_okay=False),
        help="Prompts as text lines, JSONL records, or a .json list.",
    )
    @click.option(
        "--output-dir",
        required=True,
        type=click.Path(file_okay=False),
        help=(
            "Destination for reports and target artifacts when using existing references; "
            "with --reference-config, artifacts use temporary storage or --artifacts-dir."
        ),
    )
    @click.option(
        "--num-samples", type=click.IntRange(min=1), help="Evaluate only the first N prompts."
    )
    @click.pass_context
    def command(
        ctx: click.Context,
        visual_gen_args: str | None,
        reference_config: str | None,
        artifacts_dir: str | None,
        evaluator: str,
        evaluator_options: str | None,
        prompts: str,
        output_dir: str,
        num_samples: int | None,
    ) -> None:
        root = ctx.obj or {}
        root_config = root.get("extra_llm_api_options")
        if visual_gen_args and root_config and visual_gen_args != root_config:
            raise click.UsageError("Specify generator config only once.")
        generator_config = load_generator_config(
            visual_gen_args or root_config,
            param_hint="--config",
            explicit_cli_telemetry=root.get("explicit_cli_telemetry", False),
        )
        ids, texts = load_prompt_records(prompts, num_samples)
        if len(set(ids)) != len(ids):
            raise click.BadParameter("Prompt IDs must be unique", param_hint="--prompts")
        output = Path(output_dir).resolve()
        config = load_yaml_mapping(evaluator_options, param_hint="--evaluator-options")
        base_dir = Path(evaluator_options).resolve().parent if evaluator_options else Path.cwd()
        if artifacts_dir == "":
            raise click.BadParameter(
                "Must be a non-empty directory path", param_hint="--artifacts-dir"
            )
        if artifacts_dir and not reference_config:
            raise click.UsageError("--artifacts-dir requires --reference-config.")
        if reference_config and ({"reference_dir", "generated_dir"} & config.keys()):
            raise click.UsageError(
                "--reference-config cannot be combined with reference_dir or generated_dir."
            )
        if not evaluator_options and not reference_config:
            raise click.UsageError("Specify --evaluator-options or --reference-config.")
        generated_dir = config.pop("generated_dir", None)
        validate_video_evaluator_options(evaluator, config)
        existing = generated_dir is not None
        artifact = VIDEO_EVALUATORS[evaluator].artifact
        if not existing:
            validate_generator_config(generator_config, param_hint="--config")
            configured_model = generator_config.get("model")
            if configured_model and root.get("model") and configured_model != root["model"]:
                click.echo(
                    f"Warning: ignoring model {configured_model!r} in --config; "
                    f"using --model {root['model']!r} for target generation.",
                    err=True,
                )
            if artifact.latent:
                _validate_rmse_dimensions(generator_config, "--config")
        suffix = artifact.suffix
        reference_model = None
        reference_options: dict[str, Any] | None = None
        reference_params = None
        reference_paths = None
        artifacts = None
        if reference_config:
            from tensorrt_llm._torch.visual_gen.executor import _detect_external_launch

            try:
                external_launch = _detect_external_launch()
            except (RuntimeError, ValueError) as exc:
                raise click.UsageError(f"Invalid external launcher configuration: {exc}") from exc
            if external_launch is not None:
                raise click.UsageError(
                    "--reference-config does not support external multi-rank torchrun/srun "
                    "launches: reference workers exit before target generation. Run without "
                    "an external launcher to use spawned workers, or generate references "
                    "separately and supply reference_dir in --evaluator-options."
                )
            reference_options = load_generator_config(
                reference_config,
                param_hint="--reference-config",
                explicit_cli_telemetry=root.get("explicit_cli_telemetry", False),
            )
            reference_model = reference_options.pop("model", None) or root.get("model")
            validate_generator_config(reference_options, param_hint="--reference-config")
            if artifact.latent:
                _validate_rmse_dimensions(reference_options, "--reference-config")
            if not isinstance(reference_model, str) or not reference_model:
                raise click.UsageError("Set --model or model in --reference-config.")
            if not root.get("model"):
                raise click.UsageError("--model is required for target generation.")
            if artifacts_dir:
                parent = Path(artifacts_dir).expanduser().resolve()
                parent.mkdir(parents=True, exist_ok=True)
                artifacts = Path(mkdtemp(prefix="trtllm-eval-", dir=parent))
            else:
                artifacts = Path(ctx.with_resource(TemporaryDirectory(prefix="trtllm-eval-")))
            references = artifacts / "reference"
            references.mkdir()
            reference_paths = [references / f"{index:04d}{suffix}" for index in range(len(ids))]
            config["reference_dir"] = str(references)
            click.echo(
                f"Intermediate artifacts: {artifacts} ({'retained' if artifacts_dir else 'temporary'})"
            )
        if existing:
            media = resolve_video_directory(generated_dir, base_dir, "generated_dir")
            paths = ordered_artifact_paths(media, len(ids), suffix)
        else:
            if not root.get("model"):
                raise click.UsageError("--model is required when generated_dir is omitted.")
            media = (artifacts / "target") if artifacts else output / artifact.subdirectory
            paths = [media / f"{index:04d}{suffix}" for index in range(len(ids))]
        metric = build_video_evaluator(
            evaluator,
            config,
            base_dir,
            ids,
            output_paths=None if existing else paths,
            **({"planned_references": reference_paths} if reference_config else {}),
        )
        generator = params = None
        results = []
        generation_params = None
        try:
            output.mkdir(parents=True, exist_ok=True)
            for report in ("results.json", "results.jsonl"):
                (output / report).unlink(missing_ok=True)
            if reference_options is not None:
                reference_params = _generate_references(
                    reference_model, reference_options, evaluator, ids, texts, reference_paths
                )
            if not existing:
                generator, params = build_visual_generator(root["model"], generator_config)
                _prepare_params(params, evaluator)
                generation_params = params.model_dump(mode="json", exclude_none=True)
                media.mkdir(parents=True, exist_ok=True)
            with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
                for index, (prompt_id, prompt, path) in enumerate(
                    zip(ids, texts, paths, strict=True)
                ):
                    try:
                        if not existing:
                            _generate_artifact(generator, params, prompt, path, evaluator)
                        scores = metric.evaluate(prompt_id, prompt, path)
                        if results and scores.keys() != results[0]["scores"].keys():
                            raise ValueError("Scored modalities must match across all prompts")
                        results.append(
                            {
                                "id": prompt_id,
                                "prompt": prompt,
                                artifact.result_key: str(path)
                                if existing or artifacts
                                else str(path.relative_to(output)),
                                "scores": scores,
                            }
                        )
                    except (ValueError, RuntimeError, OSError) as exc:
                        raise click.ClickException(
                            f"Prompt index {index} (id={prompt_id!r}): {exc}"
                        ) from exc
                    if reference_paths:
                        results[-1]["reference_path"] = str(reference_paths[index])
                    stream.write(json.dumps(results[-1]) + "\n")
                    stream.flush()
            aggregate = {
                name: sum(row["scores"][name] for row in results) / len(results)
                for name in results[0]["scores"]
            }
            payload = {
                "evaluator": evaluator,
                "evaluator_options": evaluator_options,
                "generator_model": None if existing else root["model"],
                "generation_params": generation_params,
                "aggregation": "mean",
                "aggregate_scores": aggregate,
                "results": results,
            }
            if reference_config:
                payload.update(
                    reference_model=reference_model,
                    reference_config=reference_config,
                    reference_generation_params=reference_params,
                    artifacts_retained=artifacts_dir is not None,
                    artifacts_dir=str(artifacts),
                )
            (output / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        finally:
            try:
                if generator is not None:
                    _close_runtime(generator)
            finally:
                metric.close()
        click.echo(f"Aggregate scores: {aggregate}")
        click.echo(f"Results: {output / 'results.json'}")
