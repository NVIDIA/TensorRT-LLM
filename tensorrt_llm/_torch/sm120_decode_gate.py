# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one gate for the opt-in SM120 (RTX PRO) Qwen3.5 decode optimizations.

Every option is off by default and then this module does nothing. When an option is
switched on explicitly, :func:`validate` checks once, at config-load time, that the
hardware, parallel mapping and model shapes it was tuned for are present, and raises a
``ValueError`` naming the option otherwise. No option silently turns itself off.
Covers ``linear_attention_config`` (``sm120_ba_kernel``, ``replay_value_tile``,
``keep_fp8_qkvz``) and ``host_allreduce_config``.
"""
import functools
from typing import Optional

import torch

QWEN3_5_ARCHITECTURES = frozenset({
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
})


@functools.lru_cache(maxsize=None)
def _capability(device_index: int) -> tuple:
    return tuple(torch.cuda.get_device_capability(device_index))


def _resolve_device(device) -> int:
    if isinstance(device, torch.device):
        device = device.index
    return torch.cuda.current_device() if device is None else int(device)


def device_capability(device=None) -> tuple:
    """Compute capability of a CUDA device (index, ``torch.device`` or None for the current one), cached per device."""
    if not torch.cuda.is_available():
        return (0, 0)
    return _capability(_resolve_device(device))


def _sm_count() -> int:
    return torch.cuda.get_device_properties(_resolve_device(None)).multi_processor_count


def is_sm120(device=None) -> bool:
    return device_capability(device) == (12, 0)


def host_allreduce_topology_error(mapping) -> Optional[str]:
    """Why ``mapping`` cannot run the host-memory all-reduce, or None."""
    if mapping.tp_size != 4:
        return f"needs tp_size == 4 (got {mapping.tp_size})"
    if mapping.pp_size != 1 or mapping.cp_size != 1:
        return f"needs pp_size == 1 and cp_size == 1 (got {mapping.pp_size}, {mapping.cp_size})"
    if mapping.enable_attention_dp:
        return "is not supported with attention data parallelism"
    if mapping.world_size > mapping.gpus_per_node:
        return "needs a single node"
    return None


def validate(llm_args, mapping, model_config) -> None:
    """Raise ValueError if an explicitly enabled option does not fit this system."""
    la = getattr(llm_args, "linear_attention_config", None)
    ha = getattr(llm_args, "host_allreduce_config", None)
    if la is None or ha is None:  # llm_args types without these options
        return
    if not (la.sm120_ba_kernel or la.replay_value_tile is not None or la.keep_fp8_qkvz
            or ha.enabled):
        return
    top = model_config.pretrained_config
    pc = getattr(top, "text_config", None) or top  # multimodal wrappers nest the text model
    if (la.sm120_ba_kernel or ha.enabled) and not is_sm120():
        raise ValueError(
            "linear_attention_config.sm120_ba_kernel / host_allreduce_config.enabled need an "
            f"SM120 GPU (compute capability 12.0), found {device_capability()}")
    if la.sm120_ba_kernel and not hasattr(pc, "linear_num_value_heads"):
        raise ValueError("linear_attention_config.sm120_ba_kernel needs a model with "
                         "Gated DeltaNet layers (Qwen3-Next / Qwen3.5)")
    if la.replay_value_tile is not None:
        dims = getattr(pc, "linear_key_head_dim", None), getattr(pc, "linear_value_head_dim", None)
        if dims != (128, 128):
            raise ValueError("linear_attention_config.replay_value_tile needs Gated DeltaNet "
                             f"128x128 head dims, found {dims}")
    if la.keep_fp8_qkvz:
        architectures = getattr(top, "architectures", None) or [None]
        if architectures[0] not in QWEN3_5_ARCHITECTURES:
            raise ValueError("linear_attention_config.keep_fp8_qkvz is implemented for Qwen3.5 / Qwen3.6 "
                             f"checkpoints only, found architecture {architectures[0]}")
        quant_algo = getattr(model_config.quant_config, "quant_algo", None)
        if getattr(quant_algo, "name", None) != "FP8_BLOCK_SCALES":
            raise ValueError("linear_attention_config.keep_fp8_qkvz needs an FP8 block-scale "
                             f"checkpoint, found quant_algo={quant_algo}")
    if ha.enabled:
        error = host_allreduce_topology_error(mapping)
        if error is not None:
            raise ValueError(f"host_allreduce_config.enabled {error}")
        sm_count = _sm_count()
        if ha.num_blocks > sm_count:
            raise ValueError(f"host_allreduce_config.num_blocks={ha.num_blocks} exceeds the {sm_count} SMs of "
                             "this GPU; the spinning kernel can stall when its blocks are not all resident")
        if getattr(pc, "hidden_size", None) is None:
            raise ValueError("host_allreduce_config.enabled needs pretrained_config.hidden_size")
