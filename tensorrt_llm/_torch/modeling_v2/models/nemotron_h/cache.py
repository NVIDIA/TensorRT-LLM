# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate and bind Ultra's paged attention and recurrent state pools."""

from typing import NamedTuple

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2LayerCache
from tensorrt_llm._torch.pyexecutor.resource_manager import is_context_only_kv_cache
from tensorrt_llm.logger import logger


class BoundCache(NamedTuple):
    """Views owned by one cache manager, including the physical KV pool rows."""

    cm: object
    pool_row: dict[int, int]
    conv: dict[int, torch.Tensor]
    ssm: dict[int, torch.Tensor]
    verify_states: dict[int, Mamba2LayerCache]
    stochastic_rounding: bool
    philox_rounds: int
    seed_base: int


def bind_cache_manager(
    md: AttentionMetadata, d, config: ModelConfig, previous: BoundCache | None
) -> BoundCache:
    """Rebuild views after capacity estimation replaces the warmup manager."""
    cm = md.kv_cache_manager
    if cm is None:
        raise RuntimeError("Ultra requires a paged KV cache")
    if previous is not None and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cannot replace the Ultra KV cache manager during CUDA graph capture")
    if md.effective_beam_width != 1 or md.cache_indirection is not None:
        raise ValueError("Ultra does not support beam search")
    if md.is_cross:
        raise ValueError("Ultra does not support cross attention")
    for name in ("get_conv_states", "get_ssm_states", "layer_offsets"):
        if not hasattr(cm, name):
            raise RuntimeError(f"{type(cm).__name__} lacks {name} for Ultra hybrid state")

    # The physical pool row can differ from the attention layer's ordinal.
    pool_row = {i: cm.layer_offsets[i] for i in d.attn_layers}
    conv = {i: cm.get_conv_states(i) for i in d.mamba_layers}
    ssm = {i: cm.get_ssm_states(i) for i in d.mamba_layers}
    quant = config.quant_config
    ssm_dtype = quant.mamba_ssm_cache_dtype
    conv_shape = (d.conv_r, d.conv_kernel - 1)
    ssm_shape = (d.heads_r, d.head_dim_ssm, d.ssm_state)
    for layer in d.mamba_layers:
        c, s = conv[layer], ssm[layer]
        if c.shape[1:] != conv_shape:
            raise RuntimeError(
                f"Layer {layer} conv state pool has shape {tuple(c.shape[1:])}, expected {conv_shape}"
            )
        if s.shape[1:] != ssm_shape or s.dtype != ssm_dtype:
            raise RuntimeError(
                f"Layer {layer} SSM state pool has shape {tuple(s.shape[1:])} and dtype "
                f"{s.dtype}, expected {ssm_shape} and {ssm_dtype}"
            )
    verify_states = {}
    replay = False
    intermediate_bytes = 0
    # A prefill can be followed by verification on an aggregated worker.
    # Only a context-only cache omits these buffers for its entire lifetime.
    if config.spec_config is not None and not is_context_only_kv_cache(cm):
        for layer in d.mamba_layers:
            cache = cm.mamba_layer_cache(layer)
            if cache.intermediate_conv_window is None:
                raise RuntimeError("MTP requires the Mamba intermediate convolution cache")
            if cache.intermediate_ssm is None:
                replay = True
                if (
                    cache.old_x is None
                    or cache.old_B is None
                    or cache.old_dt is None
                    or cache.old_dA_cumsum is None
                    or cache.cache_buf_idx is None
                    or cache.prev_num_accepted_tokens is None
                ):
                    raise RuntimeError(
                        "MTP requires Mamba SSM replay history or intermediate state"
                    )
            else:
                if cache.intermediate_ssm.dtype != ssm_dtype:
                    raise RuntimeError(
                        f"MTP intermediate SSM state has dtype {cache.intermediate_ssm.dtype}, "
                        f"expected {ssm_dtype}"
                    )
                intermediate_bytes += (
                    cache.intermediate_ssm.numel() * cache.intermediate_ssm.element_size()
                )
            verify_states[layer] = cache
    logger.info(
        f"Ultra Modeling V2 Mamba cache uses SSM {ssm_dtype}, convolution {conv[d.mamba_layers[0]].dtype}, "
        f"and {intermediate_bytes / (1 << 30):.2f} GiB of intermediate SSM state, "
        f"replay={replay}, stochastic_rounding={quant.mamba_ssm_stochastic_rounding}, "
        f"philox_rounds={quant.mamba_ssm_philox_rounds}"
    )
    return BoundCache(
        cm,
        pool_row,
        conv,
        ssm,
        verify_states,
        quant.mamba_ssm_stochastic_rounding,
        quant.mamba_ssm_philox_rounds,
        config.mapping.tp_rank << 60,
    )
