# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router of the Praxis-1 family: one target per checkpoint, precision, GPU and parallel layout."""

from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from ....config import DiffusionPipelineConfig
    from ....pipeline import BasePipeline

# SM versions the functional BF16 target supports. The ops would pick their SM100 kernels on
# SM103 and their SM120 kernels on SM121 (see ``ops.moe``), but neither GPU has been validated,
# so the router does not claim them.
SUPPORTED_SM_VERSIONS = (100, 120)

_PARALLEL_SIZES = (
    "tp_size",
    "ulysses_size",
    "ring_size",
    "attn2d_size",
    "cfg_size",
    "parallel_vae_size",
    "text_encoder_tp_size",
)


def _sm_version() -> int:
    """SM version of the GPU this process loads on: the current CUDA device.

    The worker selects its GPU before it loads, so this is that GPU even on a node with
    mixed GPUs, where ``tensorrt_llm._utils.get_sm_version`` would read device 0.
    """
    import torch

    if not torch.cuda.is_available():
        return -1
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return major * 10 + minor


def _unsupported_options(config: "DiffusionPipelineConfig") -> list[str]:
    """Deployment options the functional target would otherwise ignore or fail on."""
    requested = {
        "CUDA graphs (cuda_graph_config)": config.cuda_graph.enable,
        "step caching (cache_config)": config.cache is not None,
        # The target picks its attention kernel per GPU.
        "attention_config": config.attention != type(config.attention)(),
        "runtime LoRA (runtime_lora_config)": config.runtime_lora is not None,
        # One request is one call of one episode.
        "batching_config.max_batch_size > 1": config.batching.max_batch_size > 1,
    }
    return [name for name, on in requested.items() if on]


def route(config: "DiffusionPipelineConfig", checkpoint_dir: str) -> Type["BasePipeline"]:
    """Return the Praxis-1 target for this deployment, or raise naming what is supported.

    ``AutoPipeline`` calls this family router before construction. The functional target serves every
    Praxis-1 checkpoint, so ``checkpoint_dir`` does not change the choice.
    """
    # A QuantConfig without an algorithm, such as an explicit full-precision VAE override, is BF16.
    for what, quant in (
        ("quantization", config.quant_config),
        ("VAE quantization", config.vae_conv_quant_config),
    ):
        if quant is not None and quant.quant_algo is not None:
            raise NotImplementedError(
                f"Praxis-1 runs in BF16 only; {what} ({quant.quant_algo}) is not supported yet."
            )
    if config.quant_config_dict:
        raise NotImplementedError(
            "Praxis-1 runs in BF16 only; per-layer quantization (quant_config_dict) is an "
            "unsupported override."
        )
    parallel = config.parallel
    layout = {name: getattr(parallel, name) for name in _PARALLEL_SIZES}
    if (
        parallel.n_workers != 1
        or parallel.parallel_vae_size != 1
        or parallel.text_encoder_tp_size != 1
    ):
        sizes = ", ".join(f"{name}={value}" for name, value in layout.items())
        raise NotImplementedError(f"Praxis-1 runs on one GPU; got {sizes}.")
    if config.cpu_offload_config.enable:
        raise NotImplementedError(
            "Praxis-1 does not support CPU offload: its packed MoE expert banks stay on the GPU."
        )
    unsupported = _unsupported_options(config)
    if unsupported:
        raise NotImplementedError(f"Praxis-1 does not support {', '.join(unsupported)} yet.")
    sm = _sm_version()
    if sm not in SUPPORTED_SM_VERSIONS:
        raise NotImplementedError(
            f"Praxis-1 supports SM versions {list(SUPPORTED_SM_VERSIONS)}; this GPU is SM{sm}."
        )
    from .praxis1.pipeline import Praxis1Pipeline

    return Praxis1Pipeline
