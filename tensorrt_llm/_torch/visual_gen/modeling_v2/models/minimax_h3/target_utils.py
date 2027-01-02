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
from tensorrt_llm.logger import logger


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
    rewrote_backend = (
        attn is not None
        and str(getattr(attn, "backend", "") or "").upper() == "CUTEDSL"
        and getattr(attn, "quant_attention_config", None) is None
        and getattr(attn, "sparse_attention_config", None) is None
    )
    tc = getattr(cfg, "torch_compile", None)
    if tc is not None and getattr(tc, "enable_autotune", False):
        cfg.torch_compile = tc.model_copy(update={"enable_autotune": False})
        logger.info(
            "MiniMax-H3 SM100 target disables torch_compile.enable_autotune on normalized config%s.",
            f" (internal attention adapter={internal_backend})" if rewrote_backend else "",
        )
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


_BF16_DTYPES = (None, torch.bfloat16, "bfloat16", "bf16", "torch.bfloat16")
_SM100_ARCH_STRINGS = frozenset({"sm_100", "sm100", "100"})


def is_sm100_target_arch(target_arch: object) -> bool:
    """Return True when ``target_arch`` selects SM100."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import Arch

    if isinstance(target_arch, bool):
        return False
    if target_arch in (Arch.SM_100, 100):
        return True
    if isinstance(target_arch, str):
        return target_arch.strip().lower() in _SM100_ARCH_STRINGS
    value = getattr(target_arch, "value", None)
    if value is not None and value is not target_arch:
        return is_sm100_target_arch(value)
    return False


def is_dense_cutedsl_bf16_graph_off(config: Any) -> bool:
    """Rank-invariant predicate shared across SM100 BF16 dense graph-off CUTEDSL targets."""
    if config is None:
        return False

    dev = getattr(config, "device", "cuda")
    if dev is None:
        dev = "cuda"
    if isinstance(dev, torch.device):
        if dev.type != "cuda":
            return False
    elif not str(dev).strip().lower().startswith("cuda"):
        return False

    extra_attrs = getattr(config, "extra_attrs", None) or {}
    if isinstance(extra_attrs, dict):
        if extra_attrs.get("workflow", "fl2va") == "ref2va":
            return False
        if extra_attrs.get("ulysses_peer_write", True) is False:
            return False

    if getattr(config, "runtime_lora", None) is not None:
        return False

    cuda_graph = getattr(config, "cuda_graph", None)
    if cuda_graph is not None and bool(getattr(cuda_graph, "enable", False)):
        return False

    torch_compile = getattr(config, "torch_compile", None)
    if torch_compile is not None:
        if not bool(getattr(torch_compile, "enable", True)):
            return False
        if bool(getattr(torch_compile, "enable_fullgraph", False)):
            return False

    cpu_offload = getattr(config, "cpu_offload_config", None)
    if cpu_offload is not None and bool(getattr(cpu_offload, "enable", False)):
        return False

    try:
        primary_cfg = getattr(config, "primary_model_config", None)
    except KeyError:
        primary_cfg = None

    pretrained_cfg = (
        getattr(primary_cfg, "pretrained_config", None) if primary_cfg is not None else None
    )
    if pretrained_cfg is not None:
        if getattr(pretrained_cfg, "_fasth3_manifest", None):
            return False
        for attr in ("torch_dtype", "dtype"):
            if getattr(pretrained_cfg, attr, None) not in _BF16_DTYPES:
                return False
        ckpt_q = getattr(pretrained_cfg, "quantization_config", None)
        if isinstance(ckpt_q, dict) and ckpt_q.get("quant_algo") is not None:
            return False
        if (
            ckpt_q is not None
            and not isinstance(ckpt_q, dict)
            and getattr(ckpt_q, "quant_algo", None) is not None
        ):
            return False

    for cfg_obj in (config, primary_cfg):
        if cfg_obj is None:
            continue
        if getattr(cfg_obj, "cache", None) is not None:
            return False
        for attr in ("torch_dtype", "dtype"):
            if getattr(cfg_obj, attr, None) not in _BF16_DTYPES:
                return False
        if bool(getattr(cfg_obj, "dynamic_weight_quant", False)):
            return False
        if bool(getattr(cfg_obj, "force_dynamic_quantization", False)):
            return False
        quant_cfg = getattr(cfg_obj, "quant_config", None)
        if quant_cfg is not None and getattr(quant_cfg, "quant_algo", None) is not None:
            return False
        quant_cfg_dict = getattr(cfg_obj, "quant_config_dict", None)
        if quant_cfg_dict:
            for sub_qcfg in quant_cfg_dict.values():
                if sub_qcfg is not None and getattr(sub_qcfg, "quant_algo", None) is not None:
                    return False

    vae_qcfg = getattr(config, "vae_conv_quant_config", None)
    if vae_qcfg is not None and getattr(vae_qcfg, "quant_algo", None) is not None:
        return False
    if bool(getattr(config, "vae_conv_dynamic_weight_quant", False)) or bool(
        getattr(config, "vae_conv_dynamic_activation_quant", False)
    ):
        return False

    attn = getattr(config, "attention", None)
    if attn is None and primary_cfg is not None:
        attn = getattr(primary_cfg, "attention", None)
    if attn is None:
        return False
    if getattr(attn, "sparse_attention_config", None) is not None:
        return False
    if getattr(attn, "quant_attention_config", None) is not None:
        return False
    if getattr(attn, "quant_config", None) is not None:
        return False
    raw_backend = getattr(attn, "backend", None)
    if raw_backend is None:
        return False
    backend = str(getattr(raw_backend, "value", raw_backend)).strip().upper()
    if backend != "CUTEDSL":
        return False

    parallel = getattr(config, "parallel", None)
    if parallel is not None:
        if getattr(parallel, "ulysses_head_plan", None) is not None:
            return False
        if bool(getattr(parallel, "async_ulysses", False)):
            return False
        attn2d_size = getattr(parallel, "attn2d_size", (1, 1))
        if attn2d_size is not None and tuple(attn2d_size) != (1, 1):
            return False
        if getattr(parallel, "tp_layout", None) == "token_sharded" or bool(
            getattr(parallel, "token_sharded_tp", False)
        ):
            return False

    return True


def resolve_topology(config: Any) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(world_size, ulysses_size, tp_size, cfg_size, ring_size, parallel_vae_size, te_tp_size)``."""
    vgm = getattr(config, "visual_gen_mapping", None)
    mapping = getattr(config, "mapping", None)
    parallel = getattr(config, "parallel", None)
    if vgm is not None:
        world = int(getattr(vgm, "world_size", 1))
        ulysses = int(getattr(vgm, "ulysses_size", 1))
        tp = int(getattr(vgm, "tp_size", 1))
        cfg = int(getattr(vgm, "cfg_size", 1))
        ring = int(getattr(vgm, "ring_size", 1))
        if mapping is not None and int(getattr(mapping, "tp_size", 1)) != 1:
            tp = int(getattr(mapping, "tp_size", 1))
    else:
        ulysses = int(getattr(parallel, "ulysses_size", 1)) if parallel is not None else 1
        tp = (
            int(getattr(mapping, "tp_size", 1))
            if mapping is not None
            else (int(getattr(parallel, "tp_size", 1)) if parallel is not None else 1)
        )
        cfg = int(getattr(parallel, "cfg_size", 1)) if parallel is not None else 1
        ring = int(getattr(parallel, "ring_size", 1)) if parallel is not None else 1
        world = (
            int(getattr(mapping, "world_size", ulysses * tp * cfg * ring))
            if mapping is not None
            else int(
                getattr(parallel, "n_workers", ulysses * tp * cfg * ring)
                or (ulysses * tp * cfg * ring)
            )
            if parallel is not None
            else 1
        )
    pvae = int(getattr(parallel, "parallel_vae_size", 1)) if parallel is not None else 1
    te_tp = int(getattr(parallel, "text_encoder_tp_size", 1)) if parallel is not None else 1
    return world, ulysses, tp, cfg, ring, pvae, te_tp


def has_supported_parallel_vae_split_dim(config: Any, pvae: int) -> bool:
    """Return True when ``parallel_vae_split_dim`` is compatible with SM100 tiled VAE."""
    if pvae <= 1:
        return True
    parallel = getattr(config, "parallel", None)
    return getattr(parallel, "parallel_vae_split_dim", "width") == "width"
