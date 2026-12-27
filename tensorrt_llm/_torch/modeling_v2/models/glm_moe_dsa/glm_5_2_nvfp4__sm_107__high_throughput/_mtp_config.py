# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert formats and dispatch limits for the decoder and its embedded MTP draft."""

import os

import torch

from tensorrt_llm._torch.model_config import ModelConfig, MoESelection
from tensorrt_llm._torch.modeling_v2._features import Sleep
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.moe.core.mega_moe.workspace import SUPPORTED_COMBINE_FORMATS, token_buckets
from tensorrt_llm._torch.peft.lora.validation import has_moe_lora_targets
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend, TorchLlmArgs
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp4_utils import NVFP4_SF_VEC_SIZE
from tensorrt_llm.tools.layer_wise_benchmarks.layer_truncation import build_config

from .kernels.moe.constants import GEN_TOKEN_BUCKETS


def megamoe_combine_format(capacity: int) -> str:
    """Check the combine format against all kernels the workspace binds at load."""
    # Keep BF16 partials by default. Only generic buckets can compress EP traffic.
    combine = os.environ.get("MEGAMOE_COMBINE_FORMAT", "bf16")
    if combine not in SUPPORTED_COMBINE_FORMATS:
        raise NoTarget(f"Unsupported MEGAMOE_COMBINE_FORMAT={combine!r}")
    if combine != "bf16" and any(b in GEN_TOKEN_BUCKETS for b in token_buckets(capacity, 107)):
        raise NoTarget(f"GLM generation buckets require MEGAMOE_COMBINE_FORMAT=bf16, got {combine}")
    return combine


def _expert_projections_excluded(
    model_config: ModelConfig, layer_idx: int, submodules: tuple[str, ...]
) -> bool:
    """Each expert table needs one format for every gate, up and down projection."""
    quant = model_config.quant_config
    # The table check already covers layer and table exclusions such as "model.layers.78*".
    if not any(
        ".experts." in rule
        or rule.startswith("re:")
        or any(c in rule.removesuffix("*") for c in "*?[")
        for rule in quant.exclude_modules or ()
    ):
        return False
    excluded = None
    for expert in range(model_config.pretrained_config.n_routed_experts):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            skip = any(
                quant.is_module_excluded_from_quantization(f"{prefix}{expert}.{projection}")
                for prefix in submodules
            )
            if excluded is not None and skip != excluded:
                raise NoTarget(
                    f"GLM high-throughput layer {layer_idx} mixes expert formats. "
                    "Exclude all expert projections or none of them."
                )
            excluded = skip
    return bool(excluded)


def _checkpoint_experts_quant(model_config: ModelConfig, layer_idx: int) -> QuantConfig:
    """Read the checkpoint format of one routed expert table.

    A checkpoint may number embedded draft layers after the decoder or from zero
    in a separate MTP namespace. An exclusion wins over either spelling.
    """
    default = model_config.quant_config
    layer_quant_configs = model_config.quant_config_dict or {}
    prefixes = [f"model.layers.{layer_idx}.mlp.experts"]
    num_hidden_layers = model_config.pretrained_config.num_hidden_layers
    if layer_idx >= num_hidden_layers:
        prefixes.append(f"mtp.layers.{layer_idx - num_hidden_layers}.mlp.experts")

    if any(default.is_module_excluded_from_quantization(name) for name in prefixes):
        return QuantConfig(kv_cache_quant_algo=default.kv_cache_quant_algo)

    # The whole expert table is a single pair of GEMM operands.
    submodules = tuple(prefix + "." for prefix in prefixes)
    selected = None
    for name, quant_config in layer_quant_configs.items():
        if name in prefixes or name.startswith(submodules):
            if quant_config.quant_algo == QuantAlgo.NO_QUANT:
                quant_config = QuantConfig(kv_cache_quant_algo=default.kv_cache_quant_algo)
            if selected is not None and selected.quant_algo != quant_config.quant_algo:
                raise NoTarget(
                    f"GLM high-throughput layer {layer_idx} mixes expert formats "
                    f"{selected.quant_algo} and {quant_config.quant_algo} at {name}"
                )
            selected = quant_config
    if selected is None and default.quant_algo == QuantAlgo.MIXED_PRECISION:
        # Mixed checkpoints only list the modules they quantized.
        return QuantConfig(kv_cache_quant_algo=default.kv_cache_quant_algo)
    quant = selected if selected is not None else default
    if quant.quant_algo is not None and _expert_projections_excluded(
        model_config, layer_idx, submodules
    ):
        return QuantConfig(kv_cache_quant_algo=default.kv_cache_quant_algo)
    return quant


def resolve_experts_quant_config(model_config: ModelConfig, layer_idx: int) -> QuantConfig:
    """Use the same validated format for target routing and operand construction."""
    quant = _checkpoint_experts_quant(model_config, layer_idx)
    config = model_config.pretrained_config
    draft = layer_idx >= config.num_hidden_layers
    backend = model_config.moe_backend
    if draft:
        selection = MoESelection.for_draft(
            model_config.spec_config,
            target_pinned=model_config.moe_tactic is not None,
            load_balancer=None,
        )
        # The V2 resolver checks tactic pins separately for the target and the draft.
        if selection is not None and selection.backend is not None:
            backend = selection.resolve_backend(config.architectures[0], quant)
        # The checkpoint's BF16 draft inherits the trunk's family preference by default.
        if quant.quant_algo is None and backend in ("MEGAMOE_CUTEDSL", "CUTLASS"):
            return quant

    # MegaMoE also quantizes activations. Weight-only W4A16 is a different layout.
    if backend == "MEGAMOE_CUTEDSL" and quant.quant_algo in (
        QuantAlgo.NVFP4,
        QuantAlgo.NVFP4_AWQ,
        QuantAlgo.NVFP4_ARC,
    ):
        width = getattr(config, "moe_intermediate_size", None)
        # The kernel groups four scale vectors across the combined gate and up projections.
        gate_up_alignment = 4 * NVFP4_SF_VEC_SIZE
        if not isinstance(width, int) or width <= 0 or (2 * width) % gate_up_alignment:
            raise NoTarget(
                "GLM high-throughput NVFP4 experts need a positive moe_intermediate_size "
                f"with 2 * moe_intermediate_size divisible by {gate_up_alignment}, got {width}"
            )
        return quant
    raise NoTarget(
        f"GLM high-throughput layer {layer_idx} cannot run "
        f"{quant.quant_algo or 'BF16'} experts with moe_backend={backend}; "
        "expected NVFP4 MegaMoE or a BF16 CUTLASS MTP layer"
    )


def cutlass_rows_per_rank(model_config: ModelConfig) -> int:
    """Bound a sender before rounding up the number of rank-major dispatches."""
    limit = model_config.moe_max_num_tokens
    peers = model_config.mapping.moe_ep_size
    if limit is None or limit < peers:
        raise NoTarget(
            f"GLM BF16 MTP needs moe_max_num_tokens >= moe_ep_size ({peers}), got {limit}"
        )
    return min(model_config.max_num_tokens, limit // peers)


def plan_external_comm_dp_chunks(
    counts: list[int], ep_rank: int, rows_per_rank: int
) -> list[tuple[slice, list[int]]]:
    """Pair real local rows with the counts all peers must use for dispatch.

    Each rank spreads its rows evenly, putting the remainder first. An empty
    slice still sends one placeholder whenever another rank has work.
    """
    chunks = ceil_div(max(counts), rows_per_rank)
    steps = []
    start = 0
    for i in range(chunks):
        sizes = counts if chunks == 1 else [ceil_div(n - i, chunks) for n in counts]
        end = start + sizes[ep_rank]
        steps.append((slice(start, end), [max(1, n) for n in sizes]))
        start = end
    return steps


def _active_config(model_config: ModelConfig) -> ModelConfig:
    """The layer benchmark moves MTP after the retained decoder layers."""
    active = build_config(model_config.pretrained_config)
    if active is model_config.pretrained_config:
        return model_config
    return model_config.copy_with(pretrained_config=active)


def _decoder_moe_layers(model_config: ModelConfig) -> range:
    config = model_config.pretrained_config
    freq = config.moe_layer_freq
    start = ceil_div(config.first_k_dense_replace, freq) * freq
    return range(start, config.num_hidden_layers, freq)


def supports_sleep(feature: Sleep) -> bool:
    """Neither the retained decoder layers nor the draft may need the symmetric workspace."""
    active = _active_config(feature.model_config)
    if _decoder_moe_layers(active):
        return False
    if active.spec_config is None:
        return True
    draft = resolve_experts_quant_config(active, active.pretrained_config.num_hidden_layers)
    return draft.quant_algo is None


def check_moe_config(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """Check only layers the decoder and its one repeated MTP step will construct."""
    config = model_config.pretrained_config
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget(
            f"GLM high-throughput needs BF16 activations, got {model_config.torch_dtype}"
        )
    limit = model_config.moe_max_num_tokens
    if limit is None or limit <= 0:
        raise NoTarget("GLM high-throughput needs a positive moe_max_num_tokens")
    if has_moe_lora_targets(model_config.lora_config):
        raise NoTarget("GLM high-throughput does not support LoRA on routed experts")
    if getattr(config, "gate_cls", None) is not None:
        raise NoTarget("GLM high-throughput requires the checkpoint router, not a custom gate_cls")
    first = getattr(config, "first_k_dense_replace", None)
    freq = getattr(config, "moe_layer_freq", None)
    if not isinstance(first, int) or not 0 <= first < config.num_hidden_layers:
        raise NoTarget(
            f"GLM high-throughput needs routed layers, got first_k_dense_replace={first}"
        )
    if not isinstance(freq, int) or freq <= 0:
        raise NoTarget(f"GLM high-throughput needs a positive moe_layer_freq, got {freq}")

    model_config = _active_config(model_config)
    active = model_config.pretrained_config
    num_layers = active.num_hidden_layers
    # Standalone compilation traces the decoder, not the MTP worker. PrefillTarget checks piecewise.
    standalone_compile = (
        llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
        and llm_args.torch_compile_config is not None
    )
    decoder_moe = _decoder_moe_layers(model_config)
    for layer_idx in decoder_moe:
        resolve_experts_quant_config(model_config, layer_idx)
        # AOTAutograd cannot trace mutations of mixed-dtype views of the same symmetric buffer.
        if standalone_compile:
            raise NoTarget(
                "GLM high-throughput MegaMoE decoder layers do not support "
                "standalone torch_compile_config"
            )
    has_megamoe = bool(decoder_moe)
    spec = model_config.spec_config
    if spec is not None:
        if spec.uses_external_draft_model or spec.uses_replacement_heads:
            raise NoTarget("GLM high-throughput requires the checkpoint's own MTP layer and head")
        layers = getattr(active, "num_nextn_predict_layers", None)
        if not isinstance(layers, int) or layers < 1 or num_layers < first or num_layers % freq:
            raise NoTarget(f"GLM high-throughput needs an MTP MoE at layer {num_layers}")
        draft = resolve_experts_quant_config(model_config, num_layers)
        if draft.quant_algo is None:
            cutlass_rows_per_rank(model_config)
        else:
            has_megamoe = True
    if has_megamoe:
        megamoe_combine_format(min(limit, model_config.max_num_tokens))
