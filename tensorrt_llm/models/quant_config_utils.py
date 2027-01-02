# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Mapping

from tensorrt_llm._errors import ConfigInputError, UnsupportedError
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def _parse_quant_args(quant_args: Mapping[str, object]) -> tuple[object, object]:
    """Extract (num_bits, normalized_type) using compressed-tensors QuantizationArgs defaults."""
    num_bits = quant_args.get("num_bits", 8)
    quant_type = quant_args.get("type")
    if quant_type is None:
        quant_type = "int"
    elif isinstance(quant_type, str):
        quant_type = quant_type.lower()
    return num_bits, quant_type


def update_quant_config_from_compressed_tensors(
    quant_config: QuantConfig, hf_quant_config: Mapping[str, object]
) -> None:
    """Populate ``quant_config`` from an llm-compressor compressed-tensors config.

    Accepted recipes:
    - FP8: 8-bit ``float`` weights and ``input_activations`` with either
      ``channel``/``token`` (``FP8_PER_CHANNEL_PER_TOKEN``) or
      ``block``/``group`` with ``group_size=128`` (``FP8_BLOCK_SCALES``).
    - NVFP4: 4-bit ``float`` ``tensor_group`` weights and ``input_activations``
      with ``group_size=16``.
    - Weight-only MXFP4: ``format="mxfp4-pack-quantized"`` or 4-bit ``float``
      ``group`` weights with no ``input_activations`` and ``group_size=32``.
    - Optional ``kv_cache_scheme``: 8-bit ``float`` (``QuantAlgo.FP8``).

    If validation fails, ``quant_config`` is left unchanged.

    Args:
        quant_config: Target quantization configuration to mutate on success.
        hf_quant_config: Parsed ``quantization_config`` mapping from the checkpoint.

    Raises:
        ConfigInputError: If ``kv_cache_scheme`` conflicts with ``quant_config.kv_cache_quant_algo``.
        UnsupportedError: If the weight/activation recipe or NVFP4 activation
            ``group_size`` is unsupported.
        ValueError: If ``config_groups`` is missing/ambiguous or a strategy,
            ``group_size``, or ``kv_cache_scheme`` is unsupported.
    """
    config_groups = hf_quant_config.get("config_groups")
    if config_groups is None:
        raise ValueError(f"config_groups is not set in {hf_quant_config}.")

    # compressed-tensors keys config_groups by group name: custom recipes use
    # "group_0"; named preset schemes (e.g. FP8_DYNAMIC) use the scheme name.
    # This path applies a single algo globally, so resolve to one group.
    group_config = config_groups.get("group_0")
    if group_config is None:
        if len(config_groups) != 1:
            raise ValueError(
                f"Expected 'group_0' or exactly one config group, got {sorted(config_groups)}."
            )
        group_config = next(iter(config_groups.values()))
    weights_quant_config = group_config["weights"]
    weights_quant_strategy = weights_quant_config["strategy"]
    weights_num_bits, weights_quant_type = _parse_quant_args(weights_quant_config)
    quant_format = hf_quant_config.get("format")
    normalized_format = quant_format.lower() if isinstance(quant_format, str) else quant_format

    # kv_cache_scheme (llm-compressor): FP8 per-tensor KV cache. Validate
    # before the weight-algo branches and commit only after the entire recipe
    # passes validation so rejected configs never leave caller state mutated.
    pending_kv_cache_algo = None
    kv_cache_scheme = hf_quant_config.get("kv_cache_scheme")
    if kv_cache_scheme is not None:
        kv_num_bits, kv_quant_type = _parse_quant_args(kv_cache_scheme)
        if kv_num_bits == 8 and kv_quant_type == "float":
            if quant_config.kv_cache_quant_algo in (None, QuantAlgo.FP8):
                pending_kv_cache_algo = QuantAlgo.FP8
            else:
                raise ConfigInputError(
                    f"Specified kv_cache_quant_algo={quant_config.kv_cache_quant_algo}, "
                    "conflicting with FP8 KV cache from HF quant config."
                )
        else:
            raise ValueError(f"Unsupported kv_cache_scheme: {kv_cache_scheme}.")

    # MXFP4 pack-quantized (weight-only): FP4 E2M1 weights packed two per
    # uint8 with per-32-group uint8 E8M0 scales and no activation
    # quantization (e.g. Kimi K3 routed experts). Handled before reading the
    # input-activation strategy, which is null for weight-only recipes.
    if quant_format == "mxfp4-pack-quantized" or (
        weights_num_bits == 4
        and weights_quant_config.get("type") == "float"
        and weights_quant_strategy == "group"
        and group_config.get("input_activations") is None
    ):
        group_size = weights_quant_config["group_size"]
        if group_size != 32:
            raise ValueError(f"Unsupported group_size: {group_size}. Supported: 32 for MXFP4.")
        if pending_kv_cache_algo is not None:
            quant_config.kv_cache_quant_algo = pending_kv_cache_algo
        quant_config.quant_algo = QuantAlgo.W4A16_MXFP4
        quant_config.group_size = group_size
        hf_exclude_modules = hf_quant_config.get("modules_to_not_convert", None)
        quant_config.exclude_modules = list(
            dict.fromkeys((hf_exclude_modules or []) + hf_quant_config.get("ignore", []))
        )
        return

    inputs_quant_config = group_config["input_activations"]
    inputs_quant_strategy = inputs_quant_config["strategy"]
    inputs_num_bits, inputs_quant_type = _parse_quant_args(inputs_quant_config)
    pending_group_size = None

    if (
        weights_num_bits == 8
        and weights_quant_type == "float"
        and inputs_num_bits == 8
        and inputs_quant_type == "float"
        and normalized_format != "int-quantized"
    ):
        if weights_quant_strategy == "channel":
            if inputs_quant_strategy != "token":
                raise ValueError(f"Unsupported inputs_quant_strategy: {inputs_quant_strategy}.")
            pending_quant_algo = QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN
        elif weights_quant_strategy == "block":
            if inputs_quant_strategy != "group":
                raise ValueError(f"Unsupported inputs_quant_strategy: {inputs_quant_strategy}.")
            group_size = inputs_quant_config["group_size"]

            # TRT-LLM only supports group_size=128 for FP8_BLOCK_SCALES.
            if group_size != 128:
                raise ValueError(f"Unsupported group_size: {group_size}. Supported: 128.")
            pending_quant_algo = QuantAlgo.FP8_BLOCK_SCALES
            pending_group_size = group_size

        else:
            raise ValueError(
                f"Unsupported weights_quant_strategy: {weights_quant_strategy}. "
                "Supported strategies: 'channel', 'block'."
            )
    elif (
        weights_num_bits == 4
        and weights_quant_type == "float"
        and inputs_num_bits == 4
        and inputs_quant_type == "float"
        and weights_quant_strategy == "tensor_group"
        and normalized_format != "int-quantized"
    ):
        # llm-compressor NVFP4: weights FP4 with FP8 per-group scales
        # (group_size=16), scaled by an FP32 global scale.
        if inputs_quant_strategy != "tensor_group":
            raise ValueError(
                f"Unsupported inputs_quant_strategy for NVFP4: {inputs_quant_strategy}."
            )
        group_size = weights_quant_config.get("group_size")
        if group_size != 16:
            raise ValueError(f"Unsupported group_size: {group_size}. Supported: 16 for NVFP4.")
        inputs_group_size = inputs_quant_config.get("group_size")
        if inputs_group_size != 16:
            raise UnsupportedError(
                f"Unsupported input_activations group_size: {inputs_group_size}. "
                "Supported: 16 for NVFP4.",
                hint=(
                    "Use an FP8, NVFP4, or MXFP4 compressed-tensors checkpoint, "
                    "or a Model Optimizer checkpoint."
                ),
            )
        pending_quant_algo = QuantAlgo.NVFP4
        pending_group_size = group_size
    else:
        raise UnsupportedError(
            f"Unsupported compressed-tensors recipe: "
            f"weights num_bits={weights_num_bits!r} type={weights_quant_type!r}, "
            f"input_activations num_bits={inputs_num_bits!r} type={inputs_quant_type!r}, "
            f"format={quant_format!r} (an omitted type reads as 'int'). "
            "Supported: FP8 (8-bit 'float' weights and input_activations), "
            "NVFP4 (4-bit 'float' tensor_group, group_size 16), "
            "weight-only MXFP4 (group_size 32).",
            hint=(
                "Use an FP8, NVFP4, or MXFP4 compressed-tensors checkpoint, "
                "or a Model Optimizer checkpoint."
            ),
        )

    if pending_kv_cache_algo is not None:
        quant_config.kv_cache_quant_algo = pending_kv_cache_algo
    quant_config.quant_algo = pending_quant_algo
    if pending_group_size is not None:
        quant_config.group_size = pending_group_size

    hf_exclude_modules = hf_quant_config.get("modules_to_not_convert", None)
    if hf_exclude_modules is not None:
        quant_config.exclude_modules = list(
            dict.fromkeys(hf_exclude_modules + hf_quant_config.get("ignore", []))
        )
    else:
        quant_config.exclude_modules = hf_quant_config.get("ignore", [])
