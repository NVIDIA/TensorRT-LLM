# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .checkpoint import load_fasth3_manifest
from .fasth3.pipeline import FastH3Pipeline, configure_checkpoint
from .h3_bf16__sm_100__u1.pipeline import MiniMaxH3Bf16Sm100U1Pipeline
from .h3_bf16__sm_100__u2.pipeline import MiniMaxH3Bf16Sm100U2Pipeline
from .h3_bf16__sm_100__u4.pipeline import MiniMaxH3Bf16Sm100U4Pipeline
from .h3_bf16__sm_100__u8.pipeline import H3Bf16Sm100U8Pipeline
from .h3_bf16__sm_100__u8.pipeline import matches_target as matches_h3_bf16_sm100_u8
from .h3_pipeline.pipeline import MiniMaxH3Pipeline

_BF16_DTYPES = (None, torch.bfloat16, "bfloat16", "bf16", "torch.bfloat16")
_SM100_ARCH_STRINGS = frozenset({"sm_100", "sm_103", "sm100", "sm103", "100", "103"})


def _is_sm100_target_arch(target_arch: object) -> bool:
    if isinstance(target_arch, bool):
        return False
    if target_arch in (Arch.SM_100, Arch.SM_103, 100, 103):
        return True
    if isinstance(target_arch, str):
        return target_arch.strip().lower() in _SM100_ARCH_STRINGS
    value = getattr(target_arch, "value", None)
    if value is not None and value is not target_arch:
        return _is_sm100_target_arch(value)
    return False


def _is_dense_cutedsl_bf16_graph_off(config) -> bool:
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

    target_arch = getattr(config, "target_arch", None)
    if target_arch is not None and not _is_sm100_target_arch(target_arch):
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
    if bool(getattr(config, "cpu_offload", False)):
        return False

    try:
        primary_cfg = getattr(config, "primary_model_config", None)
    except KeyError:
        primary_cfg = None

    pretrained_cfg = (
        getattr(primary_cfg, "pretrained_config", None) if primary_cfg is not None else None
    )
    if pretrained_cfg is not None:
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
        dtype = getattr(cfg_obj, "torch_dtype", None)
        if dtype not in _BF16_DTYPES:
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


def _resolve_topology(config) -> tuple[int, int, int, int, int, int, int]:
    """Return (world_size, ulysses_size, tp_size, cfg_size, ring_size, parallel_vae_size, te_tp_size)."""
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


def _is_bf16_sm100_u1_eligible(config) -> bool:
    if not _is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = _resolve_topology(config)
    if (world, ulysses, tp, cfg, ring, pvae, te_tp) != (1, 1, 1, 1, 1, 1, 1):
        return False
    if not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE:
        return False
    return get_sm_version() == 100


def _has_supported_parallel_vae_split_dim(config, pvae: int) -> bool:
    if pvae <= 1:
        return True
    parallel = getattr(config, "parallel", None)
    return getattr(parallel, "parallel_vae_split_dim", "width") == "width"


def is_h3_bf16_sm100_u2(config) -> bool:
    if not _is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = _resolve_topology(config)
    if (world, ulysses, tp, cfg, ring) != (2, 2, 1, 1, 1):
        return False
    if pvae not in (1, 2) or te_tp != 1 or not _has_supported_parallel_vae_split_dim(config, pvae):
        return False
    if not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE:
        return False
    return get_sm_version() in (100, 103)


def _is_bf16_sm100_u4_target(config) -> bool:
    if not _is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = _resolve_topology(config)
    if (world, ulysses, tp, cfg, ring) != (4, 4, 1, 1, 1):
        return False
    if pvae not in (1, 4) or te_tp != 1 or not _has_supported_parallel_vae_split_dim(config, pvae):
        return False
    if not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE:
        return False
    return get_sm_version() == 100


def route(config, checkpoint_dir):
    if os.environ.get("TLLM_VISUALGEN_MODELING2_H3") is not None:
        logger.warning_once(
            "TLLM_VISUALGEN_MODELING2_H3 has been removed and has no effect; "
            "MiniMax-H3 and FastH3 always run on Modeling V2.",
            key="TLLM_VISUALGEN_MODELING2_H3_removed",
        )
    if os.environ.get("USE_CUTE_DSL_FP8_PER_TENSOR_MM", "0") == "1":
        logger.warning_once(
            "USE_CUTE_DSL_FP8_PER_TENSOR_MM is ignored by MiniMax-H3 Modeling V2; "
            "FP8 projections use cuBLAS or CUDA-core scaled GEMM.",
            key="USE_CUTE_DSL_FP8_PER_TENSOR_MM_ignored_h3",
        )
    manifest = load_fasth3_manifest(checkpoint_dir) if checkpoint_dir else {}
    if manifest:
        configure_checkpoint(config, manifest)
        return FastH3Pipeline
    if _is_bf16_sm100_u1_eligible(config):
        return MiniMaxH3Bf16Sm100U1Pipeline
    if is_h3_bf16_sm100_u2(config):
        return MiniMaxH3Bf16Sm100U2Pipeline
    if _is_bf16_sm100_u4_target(config):
        return MiniMaxH3Bf16Sm100U4Pipeline
    if _is_dense_cutedsl_bf16_graph_off(config) and matches_h3_bf16_sm100_u8(
        config, checkpoint_dir
    ):
        return H3Bf16Sm100U8Pipeline
    return MiniMaxH3Pipeline


register_pipeline(
    "MiniMaxH3ModularPipeline",
    hf_ids=[
        "MiniMaxAI/MiniMax-H3",
        "FastVideo/FastVideo-FastH3-8-Step-V2",
    ],
    defaults={"workflow": "fl2va", "ulysses_peer_write": True},
    download_patterns=[
        "modular_model_index.json",
        "fastvideo_inference.json",
        "checkpoint_content.json",
        "checkpoint_metadata.json",
        "LICENSE",
        "README.md",
        "transformer/*",
        "transformer_ref/*",
        "text_encoder/*",
        "tokenizer/*",
        "processor/*",
        "vae/*",
        "audio_vae/*",
        "scheduler/*",
        "audio_scheduler/*",
    ],
    doc=(
        "MiniMax-H3 initial BF16 support for text-to-video-with-audio and "
        "first/last-frame FL2VA or image/video/audio-conditioned Ref2VA."
    ),
    router=route,
)(MiniMaxH3Pipeline)
