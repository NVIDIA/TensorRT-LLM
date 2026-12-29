# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared config-normalization and distributed helpers for MiniMax-H3 routed targets."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import is_dataclass, replace
from typing import Any

import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._utils import mpi_disabled


def normalize_bf16_sm100_config(
    pipeline_config: DiffusionPipelineConfig,
    *,
    internal_backend: str,
) -> DiffusionPipelineConfig:
    """Return a shallow copy mapping public ``CUTEDSL`` attention to ``internal_backend``.

    Disables ``torch_compile.enable_autotune`` on the copy so callers' input configs
    stay unmodified.
    """
    cfg = copy.copy(pipeline_config)
    attn = getattr(cfg, "attention", None)
    if (
        attn is not None
        and str(getattr(attn, "backend", "") or "").upper() == "CUTEDSL"
        and getattr(attn, "quant_attention_config", None) is None
        and getattr(attn, "sparse_attention_config", None) is None
    ):
        cfg.attention = attn.model_copy(update={"backend": internal_backend})
    tc = getattr(cfg, "torch_compile", None)
    if tc is not None and getattr(tc, "enable_autotune", False):
        cfg.torch_compile = tc.model_copy(update={"enable_autotune": False})
    if getattr(cfg, "model_configs", None):
        new_mc = dict(cfg.model_configs)
        for key, value in new_mc.items():
            v_attn = getattr(value, "attention", None)
            if (
                v_attn is not None
                and str(getattr(v_attn, "backend", "") or "").upper() == "CUTEDSL"
                and getattr(v_attn, "quant_attention_config", None) is None
                and getattr(v_attn, "sparse_attention_config", None) is None
            ):
                updated_attn = v_attn.model_copy(update={"backend": internal_backend})
                if hasattr(value, "model_copy"):
                    new_mc[key] = value.model_copy(update={"attention": updated_attn})
                elif is_dataclass(value):
                    new_mc[key] = replace(value, attention=updated_attn)
                else:
                    v_copy = copy.copy(value)
                    v_copy.attention = updated_attn
                    new_mc[key] = v_copy
        cfg.model_configs = new_mc
    return cfg


def setup_text_encoder_tp_group(
    text_encoder_tp_size: int,
    world_size: int,
    rank: int,
) -> Any:
    """Create and return the local rank's text-encoder TP process group, or ``None``."""
    if text_encoder_tp_size <= 1:
        return None
    if text_encoder_tp_size < world_size and not mpi_disabled():
        raise RuntimeError(
            "MiniMax-H3 subset text_encoder_tp_size requires TLLM_DISABLE_MPI=1 "
            "so Qwen text encoder TP uses a torch process group instead of MPI collectives."
        )
    if not dist.is_initialized():
        return None
    text_encoder_tp_ranks = list(range(text_encoder_tp_size))
    if text_encoder_tp_size == world_size:
        group = dist.group.WORLD
    else:
        group = dist.new_group(
            ranks=text_encoder_tp_ranks,
            use_local_synchronization=False,
        )
    return group if rank in text_encoder_tp_ranks else None


@contextmanager
def coordinate_text_encoder_errors(
    *,
    world_size: int,
    rank: int,
    device: torch.device,
) -> Iterator[None]:
    """Propagate caught encoding failures before peers enter payload broadcasts."""
    if world_size == 1 or not dist.is_initialized():
        yield
        return

    failed_rank = torch.zeros(1, dtype=torch.int32, device=device)
    local_error: Exception | None = None
    try:
        yield
    except Exception as error:
        local_error = error
        failed_rank.fill_(rank + 1)

    dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX)
    failed_rank_id = int(failed_rank.item()) - 1
    if failed_rank_id >= 0:
        message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
        if local_error is not None:
            message += f": {local_error}"
        raise RuntimeError(message) from local_error


def broadcast_tensor_from_rank0(
    tensor: torch.Tensor | None,
    *,
    rank: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Broadcast a dynamically shaped tensor from rank 0 to all ranks."""
    if not dist.is_initialized():
        if tensor is None:
            raise ValueError("rank 0 tensor is required when distributed is not initialized.")
        return tensor.to(device=device, dtype=dtype)

    shape = torch.zeros(8, dtype=torch.long, device=device)
    if rank == 0:
        if tensor is None:
            raise ValueError("rank 0 tensor is required for MiniMax-H3 broadcast.")
        tensor = tensor.to(device=device, dtype=dtype).contiguous()
        shape[0] = tensor.ndim
        shape[1 : tensor.ndim + 1] = torch.tensor(tensor.shape, device=device)
    dist.broadcast(shape, src=0)
    ndim = int(shape[0].item())
    tensor_shape = tuple(int(value) for value in shape[1 : ndim + 1].tolist())
    if rank != 0:
        tensor = torch.empty(tensor_shape, dtype=dtype, device=device)
    assert tensor is not None
    dist.broadcast(tensor, src=0)
    return tensor


@contextmanager
def single_thread_cpu_ops(enabled: bool) -> Iterator[None]:
    """Run short multi-rank host tensor setup single-threaded to avoid OpenMP oversubscription."""
    if not enabled:
        yield
        return
    prev_threads = torch.get_num_threads()
    if prev_threads <= 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev_threads)
