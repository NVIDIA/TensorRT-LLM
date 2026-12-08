# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

MIXED_PRECISION = "MIXED_PRECISION"

# The precisions a MIXED_PRECISION checkpoint may assign, most preferred first.
_MIXED_PRECISION_CONFIGS = {
    QuantAlgo.NVFP4: QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
    QuantAlgo.FP8: QuantConfig(quant_algo=QuantAlgo.FP8),
}
_GLOB_CHARS = frozenset("*?[")


def load_fasth3_manifest(checkpoint_dir: str) -> dict:
    manifest_path = Path(checkpoint_dir) / "fastvideo_inference.json"
    if manifest_path.exists():
        with manifest_path.open() as f:
            manifest = json.load(f)
        if str(manifest.get("schema_version", "")).startswith("fasth3-"):
            return manifest
    return {}


def is_mixed_precision(quantization_config: Any) -> bool:
    """Whether checkpoint metadata describes a ModelOpt ``MIXED_PRECISION`` export."""
    return (
        isinstance(quantization_config, Mapping)
        and quantization_config.get("quant_algo") == MIXED_PRECISION
    )


def _group_quant_config(group_name: str, group_config: Any) -> QuantConfig:
    """The QuantConfig one ModelOpt ``config_groups`` entry describes.

    Weights and input activations must agree: 4-bit float with 16-element scale blocks is
    NVFP4, 8-bit float per tensor is FP8. Both are static recipes with calibrated scales in
    the checkpoint, so a ``dynamic`` group is refused.
    """
    if not isinstance(group_config, Mapping):
        raise ValueError(
            f"MIXED_PRECISION group {group_name!r} must be a mapping, got "
            f"{type(group_config).__name__}"
        )
    sections = []
    for key in ("weights", "input_activations"):
        section = group_config.get(key)
        if not isinstance(section, Mapping):
            raise ValueError(
                f"MIXED_PRECISION group {group_name!r} needs a {key!r} mapping, got "
                f"{type(section).__name__}"
            )
        sections.append(section)
    weights, activations = sections
    if weights.get("dynamic") or activations.get("dynamic"):
        raise ValueError(
            f"MIXED_PRECISION group {group_name!r} asks for dynamic quantization; only static "
            "(calibrated) NVFP4 / FP8 groups are supported"
        )
    signature = tuple(
        (section.get("num_bits"), section.get("type", "float"), section.get("group_size"))
        for section in (weights, activations)
    )
    if signature == ((4, "float", 16), (4, "float", 16)):
        return _MIXED_PRECISION_CONFIGS[QuantAlgo.NVFP4].model_copy()
    if signature == ((8, "float", None), (8, "float", None)):
        return _MIXED_PRECISION_CONFIGS[QuantAlgo.FP8].model_copy()
    raise ValueError(
        f"MIXED_PRECISION group {group_name!r} is not NVFP4 (4-bit float, group_size 16) or "
        f"per-tensor FP8 (8-bit float): weights={dict(weights)}, "
        f"input_activations={dict(activations)}"
    )


def _layer_name(name: Any, source: str) -> str:
    """A checkpoint module name of a MIXED_PRECISION table: a non-empty exact name."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"MIXED_PRECISION {source} has the invalid module name {name!r}")
    if _GLOB_CHARS.intersection(name):
        raise ValueError(
            f"MIXED_PRECISION {source} names the pattern {name!r}; a MIXED_PRECISION "
            "checkpoint assigns precisions by exact checkpoint module name"
        )
    return name


def _layer_quant_config(name: str, layer: Any) -> QuantConfig:
    """The QuantConfig one ``quantized_layers`` entry describes (static NVFP4 or FP8)."""
    if not isinstance(layer, Mapping):
        raise ValueError(
            f"MIXED_PRECISION quantized_layers[{name!r}] must be a mapping, got "
            f"{type(layer).__name__}"
        )
    algo = layer.get("quant_algo")
    config = next(
        (
            c
            for a, c in _MIXED_PRECISION_CONFIGS.items()
            if isinstance(algo, str) and a.name == algo
        ),
        None,
    )
    if config is None:
        raise ValueError(
            f"MIXED_PRECISION quantized_layers[{name!r}] has the unsupported quant_algo "
            f"{algo!r}; only NVFP4 and FP8 are supported"
        )
    expected = 16 if config.quant_algo == QuantAlgo.NVFP4 else None
    group_size = layer.get("group_size", expected)
    if type(group_size) is not type(expected) or group_size != expected:
        raise ValueError(
            f"MIXED_PRECISION quantized_layers[{name!r}] gives {config.quant_algo.name} the "
            f"group_size {group_size!r}; expected {expected!r}"
        )
    return config.model_copy()


def load_mixed_precision_quant_configs(
    quantization_config: Mapping,
) -> tuple[dict[str, QuantConfig], list[str], QuantAlgo]:
    """Parse a ModelOpt ``MIXED_PRECISION`` export (per-layer static NVFP4 / FP8).

    Each ``config_groups`` entry carries its own precision and the checkpoint module names it
    applies to (``targets``); ``quantized_layers`` lists the same assignment per module. Both
    use exact names, never patterns, and a name that receives two precisions is an error.

    Returns the union as checkpoint module name -> QuantConfig, the ``ignore`` list, and the
    algorithm most of the names carry (NVFP4 on a tie). The count is of unique checkpoint
    names, so it does not depend on how the names are grouped. Whether every quantized Linear
    is covered is checked by the model, which knows its module names.
    """
    groups = quantization_config.get("config_groups")
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("MIXED_PRECISION quantization_config has no config_groups")
    layers: dict[str, QuantConfig] = {}

    def assign(name: str, config: QuantConfig, source: str) -> None:
        previous = layers.get(name)
        if previous is not None and previous.quant_algo != config.quant_algo:
            raise ValueError(
                f"MIXED_PRECISION assigns {name!r} both {previous.quant_algo.name} and "
                f"{config.quant_algo.name} ({source})"
            )
        layers[name] = config

    for group_name, group_config in groups.items():
        config = _group_quant_config(group_name, group_config)
        targets = group_config.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"MIXED_PRECISION group {group_name!r} lists no targets")
        source = f"group {group_name!r}"
        for target in targets:
            assign(_layer_name(target, source), config, source)

    quantized_layers = quantization_config.get("quantized_layers")
    if quantized_layers is None:
        quantized_layers = {}
    if not isinstance(quantized_layers, Mapping):
        raise ValueError(
            "MIXED_PRECISION quantized_layers must be a mapping of module name to precision, "
            f"got {type(quantized_layers).__name__}"
        )
    for name, layer in quantized_layers.items():
        name = _layer_name(name, "quantized_layers")
        assign(name, _layer_quant_config(name, layer), "quantized_layers")

    ignore = quantization_config.get("ignore") or []
    if not isinstance(ignore, list) or not all(isinstance(name, str) for name in ignore):
        raise ValueError("MIXED_PRECISION ignore must be a list of module names")
    counts = Counter(config.quant_algo for config in layers.values())
    # _MIXED_PRECISION_CONFIGS lists NVFP4 first; max keeps the first of equal counts.
    dominant = max(_MIXED_PRECISION_CONFIGS, key=lambda algo: counts[algo])
    return layers, list(ignore), dominant
