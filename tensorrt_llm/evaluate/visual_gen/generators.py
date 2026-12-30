# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import click

from .config import load_yaml_mapping, split_generator_config

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen import VisualGenArgs


class VisualGenGeneratorBackend:
    def __init__(self, model: str, args: Any | None = None) -> None:
        from tensorrt_llm.visual_gen import VisualGen

        self._visual_gen = VisualGen(model=model, args=args)

    @property
    def default_params(self) -> Any:
        return self._visual_gen.default_params

    def generate(self, inputs: Sequence[str], params: Any | None = None) -> list[Any]:
        return self._visual_gen.generate(inputs=inputs, params=params)

    def close(self) -> None:
        self._visual_gen.shutdown()

    def shutdown(self) -> None:
        self.close()


def validate_generator_config(
    config: dict[str, Any], *, param_hint: str
) -> tuple[VisualGenArgs | None, dict[str, Any]]:
    """Validate generator arguments and parameter overrides without loading a model.

    Args:
        config: Loaded generator YAML.
        param_hint: CLI option to name in configuration errors.
    """
    from tensorrt_llm.visual_gen import VisualGenArgs, VisualGenParams

    try:
        args_config, params_config = split_generator_config(config, param_hint=param_hint)
        unknown = set(params_config) - VisualGenParams.model_fields.keys()
        if unknown:
            raise ValueError(f"Unknown VisualGenParams fields: {sorted(unknown)}")
        args = VisualGenArgs.from_dict(args_config) if args_config else None
        params = VisualGenParams(**params_config)
        params_config = {key: getattr(params, key) for key in params_config}
    except (ValueError, TypeError, click.BadParameter) as exc:
        raise click.BadParameter(str(exc), param_hint=param_hint) from exc
    return args, params_config


def build_visual_generator(model: str, config_path: str | dict[str, Any] | None):
    config = (
        config_path
        if isinstance(config_path, dict)
        else load_yaml_mapping(config_path, param_hint="--visual_gen_args")
    )
    visual_gen_args, generation_params_config = validate_generator_config(
        config, param_hint="--visual_gen_args"
    )
    generator = VisualGenGeneratorBackend(model=model, args=visual_gen_args)
    try:
        params = generator.default_params
        for key, value in generation_params_config.items():
            setattr(params, key, value)
    except Exception:
        generator.close()
        raise
    return generator, params
