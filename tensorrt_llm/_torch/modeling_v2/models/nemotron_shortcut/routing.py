# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select the default text generation target for the checkpoint precision and mapping."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import Any

import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.pyexecutor.runtime_hooks import class_runtime_hooks
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import LoadFormat, PrefillCudaGraphBackend
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    input_processor_for,
    moe_eplb_mode,
    recurrent_kv_cache_managers,
    recurrent_state_dtypes,
    recurrent_state_specs,
    routes,
)
from . import archs
from .deployment import check_vision_config
from .expert_placement import placement_slots

# (world size, attention DP, MoE TP, MoE EP).
_FOUR_RANK_LAYOUTS = {
    (4, False, 1, 4),
    (4, False, 2, 2),
    (4, False, 4, 1),
    (4, True, 1, 4),
    (4, True, 2, 2),
    (4, True, 4, 1),
}
_EIGHT_RANK_TP_LAYOUTS = {
    (8, False, 1, 8),
    (8, False, 2, 4),
    (8, False, 4, 2),
    (8, False, 8, 1),
}
_EIGHT_RANK_LAYOUTS = _EIGHT_RANK_TP_LAYOUTS | {
    (8, True, 1, 8),
    (8, True, 2, 4),
    (8, True, 4, 2),
    (8, True, 8, 1),
}
_EIGHT_RANK_BF16_LAYOUTS = _EIGHT_RANK_LAYOUTS
_SM90_QUANTIZED_LAYOUTS = _FOUR_RANK_LAYOUTS | _EIGHT_RANK_LAYOUTS
_QUANTIZED_LAYOUTS = _FOUR_RANK_LAYOUTS | {
    (1, False, 1, 1),
    (2, False, 1, 2),
    (2, False, 2, 1),
    (2, True, 1, 2),
    (2, True, 2, 1),
}
# Measured (compute capability, quant) -> admitted online EPLB layouts.
# New architectures and ModelCores opt in here after measurement.
_ONLINE_EPLB_LAYOUTS: dict[
    tuple[tuple[int, int], QuantAlgo], frozenset[tuple[int, bool, int, int]]
] = {
    ((10, 0), QuantAlgo.MIXED_PRECISION): frozenset(
        {(4, False, 1, 4), (4, True, 1, 4), (2, False, 1, 2), (2, True, 1, 2)}
    ),
    ((10, 3), QuantAlgo.MIXED_PRECISION): frozenset(
        {(4, False, 1, 4), (4, True, 1, 4), (2, False, 1, 2), (2, True, 1, 2)}
    ),
    ((10, 0), QuantAlgo.MXFP8): frozenset({(4, False, 1, 4)}),
    ((10, 3), QuantAlgo.MXFP8): frozenset({(4, False, 1, 4), (2, False, 1, 2)}),
}
# Validated SM90 MTP rejection sampling: (rejection_sample_method, attention DP, draft length
# schedule). Attention DP keeps a fixed draft length (see `route`).
_SM90_REJECTION_SAMPLING = frozenset(
    {
        ("standard", False, False),
        ("standard", True, False),
        ("block", False, False),
        ("block", False, True),
    }
)


def _fits_full_layouts(capability: tuple[int, int]) -> bool:
    if capability == archs.SM_100:
        return False
    if capability != archs.SM_107:
        return True
    mem_gib = archs.device_memory_gib()
    return mem_gib is None or mem_gib >= archs.MIN_FULL_LAYOUT_GIB


def _allreduce_strategy_name(raw: Any) -> str:
    if raw is None:
        return "AUTO"
    if isinstance(raw, AllReduceStrategy):
        return raw.name
    if isinstance(raw, int) and not isinstance(raw, bool):
        try:
            return AllReduceStrategy(raw).name
        except ValueError:
            return str(raw).upper()
    return str(raw).upper()


def _reachable_draft_lens(spec: Any, max_batch_size: int | None) -> set[int] | None:
    """Return the draft lengths that `draft_len_schedule` sets for batch sizes 1..max_batch_size.

    Return None if the spec has no schedule. A batch size above the largest key gets draft
    length 0, and so does every batch size of an empty schedule. A max_batch_size of None or 0
    sets no limit. When max_draft_len is set, validation turns `max_concurrency` into the
    schedule {max_concurrency: max_draft_len}.
    """
    schedule = getattr(spec, "draft_len_schedule", None)
    if schedule is None:
        return None
    if not schedule:
        return {0}
    limit = max_batch_size if (max_batch_size is not None and max_batch_size > 0) else None
    keys = sorted(schedule)
    reachable: set[int] = set()
    prev = 0
    for key in keys:
        if limit is not None and prev >= limit:
            break
        if key > prev:
            reachable.add(int(schedule[key]))
            prev = key
    if limit is None or keys[-1] < limit:
        reachable.add(0)
    return reachable


def _draft_len_schedule_can_diverge(spec: Any, max_batch_size: int | None) -> bool:
    """Return True if reachable batch sizes 1..max_batch_size map to multiple draft lengths."""
    reachable = _reachable_draft_lens(spec, max_batch_size)
    if reachable is not None:
        return len(reachable) > 1
    max_concurrency = getattr(spec, "max_concurrency", None)
    if max_concurrency is None:
        return False
    limit = max_batch_size if (max_batch_size is not None and max_batch_size > 0) else None
    return limit is None or int(max_concurrency) < limit


def _rejection_sampling_refusal(
    spec: Any, llm_args: Any, mapping: Any, compute_capability: tuple[int, int]
) -> str | None:
    """Return why MTP rejection sampling cannot serve the deployment, or None if it can.

    The sampler pads the rejected suffix of each request with -1. The draft layer embeds those
    rows as zeros (`DraftLayer.sanitize_rejected_rows`).
    """
    if compute_capability != archs.SM_90:
        return "MTP rejection sampling (use_rejection_sampling=True) runs on SM90 only."
    from tensorrt_llm._torch.pyexecutor._util import is_disagg_enabled

    if is_disagg_enabled(llm_args.cache_transceiver_config):
        # The generation server receives the drafts of the context server without their
        # proposal distribution.
        return "SM90 MTP rejection sampling does not support disaggregated serving."
    schedule = spec.draft_len_schedule is not None
    cell = (spec.rejection_sample_method, mapping.enable_attention_dp, schedule)
    if cell not in _SM90_REJECTION_SAMPLING:
        layout = "attention DP" if mapping.enable_attention_dp else "attention TP"
        detail = " and a draft length schedule" if schedule else ""
        return (
            "SM90 MTP rejection sampling does not support "
            f"rejection_sample_method={spec.rejection_sample_method!r} with {layout}{detail}."
        )
    # `_SM90_REJECTION_SAMPLING` admits a schedule only under attention TP.
    reachable = _reachable_draft_lens(spec, llm_args.max_batch_size)
    if reachable is not None and 0 in reachable:
        return (
            "SM90 attention-TP MTP rejection sampling requires a draft length schedule "
            "(draft_len_schedule or max_concurrency) that keeps drafting up to "
            f"max_batch_size={llm_args.max_batch_size}: a step without drafts leaves the MTP "
            "layer's KV and index keys unwritten."
        )
    # The proposal buffers hold max_draft_len positions. Validation compares a schedule with
    # max_draft_len only when max_draft_len is set. An unset max_draft_len becomes 1 after the
    # preference routing pass.
    if reachable is not None and (
        spec.max_draft_len is None or max(reachable) > spec.max_draft_len
    ):
        return (
            "SM90 MTP rejection sampling with a draft length schedule requires max_draft_len to "
            "cover the largest reachable draft length. Got "
            f"max_draft_len={spec.max_draft_len} and a largest reachable draft length of "
            f"{max(reachable)}."
        )
    if spec.use_relaxed_acceptance_for_thinking:
        return "SM90 MTP rejection sampling does not support use_relaxed_acceptance_for_thinking."
    if llm_args.guided_decoding_backend is not None:
        return "SM90 MTP rejection sampling does not support guided decoding."
    # Only the fused sampler verifies a greedy request against the one-hot of its argmax. The
    # other modes take a softmax at the greedy temperature, so a tie can accept a draft that is
    # not the argmax.
    if not spec.advanced_sampling_mode.is_fused:
        return (
            "SM90 MTP rejection sampling requires advanced_sampling_mode='full'; got "
            f"advanced_sampling_mode={spec.advanced_sampling_mode.value!r}."
        )
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        return "FORCE_DETERMINISTIC=1 does not support MTP rejection sampling."
    return None


def _check_rejection_proposals(
    route_target: Callable[[Any, Any, tuple[int, int]], type],
) -> Callable[[Any, Any, tuple[int, int]], type]:
    """Check that the target `route_target` selects serves MTP rejection sampling.

    A target can refuse rejection sampling: `mtp_rejection_sampling_refusal` holds the reason.
    With rejection sampling and a draft length schedule, a step can draft more tokens than the
    step before. The engine verifies the added drafts against a one-hot proposal only on a model
    whose hooks declare `rejection_fixed_proposals`. A composite runs the hooks of its
    `llm_class` and takes its refusal. A decorator keeps the returns in `route`: CI test
    selection and the native loader read the targets from the returns of the `@routes` function.
    """

    @functools.wraps(route_target)
    def route_checked(
        model_config: Any, llm_args: Any, compute_capability: tuple[int, int]
    ) -> type:
        target = route_target(model_config, llm_args, compute_capability)
        spec = model_config.spec_config
        decoder = getattr(target, "llm_class", target)
        if spec is not None and spec.use_rejection_sampling:
            refusal = decoder.mtp_rejection_sampling_refusal
            if refusal is not None:
                raise NoTarget(refusal)
        hooks = class_runtime_hooks(decoder)
        if (
            spec is not None
            and spec.use_rejection_sampling
            and spec.draft_len_schedule is not None
            and not hooks.rejection_fixed_proposals
        ):
            raise NoTarget(
                f"{target.__name__} does not declare RuntimeHooks.rejection_fixed_proposals, "
                "which MTP rejection sampling with a draft length schedule requires."
            )
        return target

    return route_checked


@routes(NemotronShortcutTextConfig.causal_lm_architecture, has_builtin=False)
@_check_rejection_proposals
def route(model_config: Any, llm_args: Any, compute_capability: tuple[int, int]) -> type:
    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    cfg = model_config.pretrained_config
    mapping = model_config.mapping
    if not archs.served(compute_capability):
        raise NoTarget(f"The text decoder requires {archs.served_names()}.")
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget("Nemotron Shortcut requires attn_backend='TRTLLM'.")
    if llm_args.torch_compile_config is not None:
        raise NoTarget(
            "Nemotron Shortcut requires torch_compile_config=None; torch.compile and "
            "piecewise prefill CUDA graphs are not supported."
        )
    if model_config.lora_config is not None:
        if mapping.enable_attention_dp:
            raise NoTarget("The decoder's LoRA projections use tensor-parallel weight shards.")
        if model_config.lora_config.lora_ckpt_source != "hf":
            raise NoTarget("The decoder requires Hugging Face PEFT adapters.")
    spec = model_config.spec_config
    if spec is not None:
        from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

        if (
            not isinstance(spec, MTPDecodingConfig)
            or not spec.spec_dec_mode.is_mtp_eagle_one_model()
            or spec.use_dynamic_tree
            or spec.speculative_model is not None
            or not getattr(cfg, "mtp_use_repeated_layer", False)
            or not getattr(cfg, "moe_shortcut_disable_mtp", False)
            or not getattr(cfg, "num_nextn_predict_layers", 0)
        ):
            raise NoTarget("The checkpoint requires linear MTP with a shared prediction layer.")
        if spec.draft_lm_head_dtype != "auto" or spec.draft_moe_dtype not in ("auto", "nvfp4"):
            raise NoTarget(
                "MTP requires draft_lm_head_dtype='auto' and draft_moe_dtype in ('auto', 'nvfp4')."
            )
        if spec.moe_backend not in (None, "AUTO"):
            raise NoTarget("MTP uses the decoder's expert backend.")
        if spec.use_rejection_sampling:
            refusal = _rejection_sampling_refusal(spec, llm_args, mapping, compute_capability)
            if refusal is not None:
                raise NoTarget(refusal)
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget("The text decoder requires BF16 activations.")
    quant = model_config.quant_config.quant_algo
    if compute_capability == archs.SM_90:
        min_sm90_gib = archs.MIN_SM90_FULL_LAYOUT_GIB
        mem_gib = archs.device_memory_gib()
        if mem_gib is not None and mem_gib < min_sm90_gib:
            if quant is None and mapping.world_size < 16:
                raise NoTarget(
                    f"The BF16 Nemotron Shortcut checkpoint requires 16 GPUs (PP2 x TP8) on SM90 "
                    f"GPUs with less than {min_sm90_gib} GiB (H100, H100 NVL, H20)."
                )
            if quant == QuantAlgo.MXFP8 and mapping.world_size < 8:
                raise NoTarget(
                    f"The MXFP8 Nemotron Shortcut checkpoint requires at least eight GPUs on SM90 "
                    f"GPUs with less than {min_sm90_gib} GiB (H100, H100 NVL, H20)."
                )
            if quant == QuantAlgo.MIXED_PRECISION and mapping.world_size < 8:
                raise NoTarget(
                    f"The NVFP4 Nemotron Shortcut checkpoint requires at least eight GPUs on SM90 "
                    f"GPUs with less than {min_sm90_gib} GiB (H100, H100 NVL, H20)."
                )
        # H200 GPUs (>= 100 GiB) require at least eight ranks for BF16 and four for MXFP8/NVFP4.
        if quant is None and mapping.world_size < 8:
            raise NoTarget(
                "The BF16 Nemotron Shortcut checkpoint requires at least eight GPUs on SM90."
            )
        if quant == QuantAlgo.MXFP8 and mapping.world_size < 4:
            raise NoTarget(
                "The MXFP8 Nemotron Shortcut checkpoint requires at least four GPUs on SM90."
            )
        if quant == QuantAlgo.MIXED_PRECISION and mapping.world_size < 4:
            raise NoTarget(
                "The NVFP4 Nemotron Shortcut checkpoint requires at least four GPUs on SM90."
            )
    elif not _fits_full_layouts(compute_capability):
        # With GB200 HBM, or on SM107 parts with less than MIN_FULL_LAYOUT_GIB, the
        # checkpoint weights need two ranks for NVFP4 and four for MXFP8; SM100 runs
        # BF16 only on eight GPUs (2x4).
        min_gib = archs.MIN_FULL_LAYOUT_GIB
        if quant is None:
            if compute_capability == archs.SM_100:
                if mapping.world_size < 8:
                    raise NoTarget(
                        "BF16 Nemotron Shortcut checkpoint requires eight GPUs (2x4) on SM100."
                    )
            else:
                raise NoTarget(
                    f"The BF16 Nemotron Shortcut checkpoint requires four SM103 or SM107 GPUs "
                    f"with at least {min_gib} GiB of memory each."
                )
        if quant == QuantAlgo.MXFP8 and mapping.world_size < 4:
            raise NoTarget(
                f"The MXFP8 Nemotron Shortcut checkpoint requires four GPUs on SM100 or on "
                f"SM107 parts with less than {min_gib} GiB of memory."
            )
        if quant == QuantAlgo.MIXED_PRECISION and mapping.world_size < 2:
            raise NoTarget(
                f"The NVFP4 Nemotron Shortcut checkpoint requires at least two GPUs on SM100 or "
                f"on SM107 parts with less than {min_gib} GiB of memory."
            )
    kv_quant = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv_quant is not None and (
        kv_quant != QuantAlgo.NVFP4 or quant != QuantAlgo.MIXED_PRECISION or cfg.index_topk is None
    ):
        raise NoTarget(
            "Quantized KV requires the mixed-precision checkpoint with sparse attention "
            "and NVFP4 pages."
        )
    cache = llm_args.kv_cache_config
    if cfg.index_topk is not None:
        if cfg.index_topk <= 0 or cfg.index_topk % 4:
            raise NoTarget("Token-sparse attention requires a positive top-k divisible by four.")
        if cfg.index_head_dim < 16 or (cfg.index_head_dim & (cfg.index_head_dim - 1)):
            raise NoTarget(
                "Token-sparse attention requires index_head_dim >= 16 and a power of two."
            )
        tpb = cache.tokens_per_block
        if tpb < 16 or (tpb & (tpb - 1)):
            raise NoTarget(
                "Token-sparse attention requires kv_cache_config.tokens_per_block >= 16 and a power of two."
            )
    if cache.max_attention_window is not None:
        raise NoTarget(
            "Nemotron Shortcut requires full-context KV retention; set "
            "kv_cache_config.max_attention_window=None."
        )
    if llm_args.enable_locality_domains:
        raise NoTarget(
            "Nemotron Shortcut requires enable_locality_domains=False; its sparse attention "
            "uses an unsplit K/V pool."
        )
    if cache.enable_kv_pool_rebalance:
        raise NoTarget(
            "Nemotron Shortcut binds its GDP state and NVFP4 K/V page views once, at the pool "
            "sizes they start with, and a rebalance can grow the pools past them; set "
            "kv_cache_config.enable_kv_pool_rebalance=False."
        )
    ssm_dtype = effective_mamba_ssm_cache_dtype(model_config, cache.mamba_ssm_cache_dtype)
    force_deterministic = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
    if ssm_dtype not in (torch.float32, torch.float16) or cache.mamba_ssm_stochastic_rounding:
        raise NoTarget(
            "The text decoder requires FP32 recurrent state (or replay-backed FP16) without "
            "Mamba stochastic rounding."
        )
    if ssm_dtype == torch.float16:
        from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_state import (
            gdp_replay_geometry_mismatch,
        )

        tp_eff = 1 if mapping.enable_attention_dp else mapping.tp_size
        draft_len = getattr(spec, "max_draft_len", 0) or 0 if spec is not None else 0
        linear_draft = spec is not None and getattr(
            spec,
            "is_linear_tree",
            draft_len == (getattr(spec, "max_total_draft_tokens", 0) or 0),
        )
        tokens_per_step = int(getattr(spec, "tokens_per_gen_step", 0)) if spec is not None else 0
        geom_mismatch = gdp_replay_geometry_mismatch(
            num_heads=cfg.gdp_num_heads,
            num_groups=cfg.gdp_num_groups,
            tp_eff=tp_eff,
            conv_kernel=cfg.gdp_conv_kernel,
            head_dim=cfg.gdp_head_dim,
            state_size=cfg.gdp_key_head_dim,
            householder=cfg.gdp_num_householder,
        )
        # TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY gates GDP replay decode so non-replay debugging stays
        # reachable; default is on ("1"); set to "0" or FORCE_DETERMINISTIC=1 to disable replay.
        replay_eligible = (
            compute_capability in ((10, 0), (10, 3))
            and spec is not None
            and linear_draft
            and not getattr(spec, "draft_len_schedule", None)
            and 2 <= tokens_per_step <= 8
            and mapping.pp_size == 1
            and geom_mismatch is None
            and os.environ.get("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY", "1") != "0"
            and not force_deterministic
        )
        if not replay_eligible:
            detail = f" (unmet geometry: {geom_mismatch})" if geom_mismatch is not None else ""
            raise NoTarget(
                f"FP16 GDP recurrent state requires linear MTP with GDP replay decode enabled{detail}."
            )
    # MV2-EXCEPTION(routing): 2x4 BF16 TP8 uses NCCL (1x8 SM103 stays AUTO).
    is_8gpu_bf16 = (
        compute_capability in ((10, 0), (10, 3))
        and quant is None
        and mapping.pp_size == 1
        and mapping.tp_size == 8
        and mapping.world_size == 8
    )
    bf16_2x4 = is_8gpu_bf16 and mapping.gpus_per_node == 4
    admitted_8gpu = bf16_2x4 or (
        is_8gpu_bf16 and compute_capability == (10, 3) and mapping.gpus_per_node == 8
    )
    if is_8gpu_bf16:
        from tensorrt_llm._utils import mpi_disabled

        if getattr(llm_args, "orchestrator_type", None) in ("ray", "rpc") or mpi_disabled():
            raise NoTarget(
                "8-GPU BF16 requires the default MPI orchestrator (see NVIDIA/TensorRT-LLM#23559)."
            )
        if not admitted_8gpu:
            raise NoTarget(
                f"8-GPU BF16 supports only 2x4 (SM100/SM103) and 1x8 (SM103); "
                f"got {compute_capability}, gpus_per_node={mapping.gpus_per_node}."
            )
    sm90_bf16_pp2 = (
        compute_capability == (9, 0)
        and quant is None
        and mapping.pp_size == 2
        and mapping.tp_size == 8
        and mapping.world_size == 16
        and mapping.gpus_per_node > 0
        and mapping.gpus_per_node % mapping.tp_size == 0
        and not mapping.enable_attention_dp
    )
    if sm90_bf16_pp2:
        if spec is not None:
            raise NoTarget(
                "The 16-GPU SM90 BF16 PP2 decoder does not support speculative decoding yet."
            )
        if (
            mapping.attn_cp_size != 1
            or mapping.moe_tp_size * mapping.moe_ep_size != mapping.tp_size
            or mapping.enable_lm_head_tp_in_adp
            or mapping.dwdp_enabled
        ):
            raise NoTarget("The 16-GPU SM90 BF16 decoder requires PP2 x TP8 with MoE TP/EP=8.")
    elif (
        mapping.world_size != mapping.tp_size
        or mapping.attn_cp_size != 1
        or mapping.moe_tp_size * mapping.moe_ep_size != mapping.world_size
        or mapping.enable_lm_head_tp_in_adp
        or mapping.dwdp_enabled
        or (mapping.is_multi_node() and not bf16_2x4)
    ):
        raise NoTarget(
            "The text decoder requires single-node attention TP/DP or 2x4 eight-rank BF16 PP1."
        )
    if compute_capability == archs.SM_90 and getattr(
        llm_args, "enable_return_routed_experts", False
    ):
        raise NoTarget("SM90 Nemotron Shortcut does not support enable_return_routed_experts=True.")
    if admitted_8gpu:
        if getattr(llm_args, "enable_return_routed_experts", False):
            raise NoTarget("8-GPU BF16 does not support enable_return_routed_experts=True.")
        if spec is not None:
            if getattr(spec, "use_relaxed_acceptance_for_thinking", False):
                raise NoTarget(
                    "8-GPU BF16 MTP does not support use_relaxed_acceptance_for_thinking."
                )
            if spec.draft_len_schedule is not None or spec.max_concurrency is not None:
                raise NoTarget("8-GPU BF16 MTP requires a fixed draft length.")
            if (
                mapping.enable_attention_dp
                and spec.acceptance_rate_window_size
                and spec.acceptance_rate_threshold is not None
            ):
                raise NoTarget(
                    "8-GPU BF16 attention-DP MTP does not support acceptance-rate cutoffs."
                )
    if compute_capability == archs.SM_90 and spec is not None and mapping.enable_attention_dp:
        if spec.draft_len_schedule is not None or spec.max_concurrency is not None:
            raise NoTarget("SM90 attention-DP MTP requires a fixed draft length.")
        if spec.acceptance_rate_window_size and spec.acceptance_rate_threshold is not None:
            raise NoTarget("SM90 attention-DP MTP does not support acceptance-rate cutoffs.")
    if spec is not None and mapping.enable_attention_dp and mapping.world_size > 1:
        if (spec.acceptance_rate_window_size or 0) > 0 and (
            spec.acceptance_rate_threshold or 0
        ) > 0:
            raise NoTarget(
                "Attention-DP MTP does not support active acceptance-rate cutoffs that can "
                "diverge draft widths across ranks."
            )
        if _draft_len_schedule_can_diverge(spec, getattr(llm_args, "max_batch_size", None)):
            raise NoTarget(
                "Attention-DP MTP requires a constant reachable draft length across ranks."
            )
    num_layers = len(cfg.block_types)
    if num_layers < mapping.pp_size:
        raise NoTarget("The checkpoint has fewer layers than pipeline stages.")
    if mapping.pp_partition is not None:
        part = mapping.pp_partition
        if (
            not isinstance(part, (list, tuple))
            or len(part) != mapping.pp_size
            or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in part)
            or sum(part) != num_layers
        ):
            raise NoTarget(
                f"Invalid pp_partition {part!r} for {num_layers} layers across "
                f"{mapping.pp_size} pipeline stages."
            )
        if mapping.pp_size > 1 and model_config.lora_config is not None:
            pp = mapping.pp_size
            expected = [num_layers // pp + (1 if r < num_layers % pp else 0) for r in range(pp)]
            if list(part) != expected:
                raise NoTarget(
                    f"Pipeline-parallel LoRA requires a uniform pp_partition matching {expected}."
                )
    if not mapping.enable_attention_dp and mapping.tp_size > 1:
        raw_llm = getattr(llm_args, "allreduce_strategy", None)
        raw_mc = getattr(model_config, "allreduce_strategy", None)
        for raw in (raw_llm, raw_mc):
            if raw is None:
                continue
            name = _allreduce_strategy_name(raw)
            if name in ("UB", "LOWPRECISION"):
                raise NoTarget(
                    f"allreduce_strategy={name} is not supported by the direct all-reduce path."
                )
        if (
            compute_capability == (9, 0)
            and mapping.pp_size == 1
            and mapping.world_size == 8
            and mapping.tp_size == 8
            and not mapping.is_multi_node()
        ):
            from tensorrt_llm._torch.distributed.allreduce_helper import (
                force_all_reduce_deterministic,
            )
            from tensorrt_llm._utils import mpi_disabled

            mc_name = _allreduce_strategy_name(raw_mc)
            effective_ar = mc_name if mc_name != "AUTO" else _allreduce_strategy_name(raw_llm)
            if (
                not force_all_reduce_deterministic()
                and effective_ar not in ("NCCL", "NCCL_SYMMETRIC")
                and (getattr(llm_args, "orchestrator_type", None) == "ray" or mpi_disabled())
            ):
                raise NoTarget(
                    "Single-node 8-rank SM90 attention-TP requires MPI or allreduce_strategy=NCCL."
                )
    lb = model_config.moe_load_balancer
    eplb_mode = moe_eplb_mode(model_config)
    online_eplb = eplb_mode == "online"
    if admitted_8gpu and eplb_mode == "static" and lb is not None and lb.num_slots is None:
        raise NoTarget("8-GPU BF16 static EPLB requires explicit num_slots.")
    try:
        placement_slots(
            model_config,
            cfg.block_types,
            ("shortcut_moe_attn", "shortcut_moe_gdp"),
            cfg.n_routed_experts,
        )
    except (ValueError, KeyError) as error:
        raise NoTarget(f"Invalid expert placement: {error}") from error
    if spec is not None and spec.draft_moe_dtype == "nvfp4":
        if quant != QuantAlgo.MIXED_PRECISION or compute_capability not in archs.SM10X:
            raise NoTarget("draft_moe_dtype='nvfp4' requires the SM10x mixed-precision target.")
        if online_eplb:
            raise NoTarget("draft_moe_dtype='nvfp4' does not support online expert placement.")
        if force_deterministic:
            raise NoTarget("FORCE_DETERMINISTIC=1 does not support draft_moe_dtype='nvfp4'.")
    if force_deterministic:
        if mapping.enable_attention_dp and mapping.world_size > 2:
            raise NoTarget(
                "FORCE_DETERMINISTIC=1 does not support attention DP over more than two ranks."
            )
        if model_config.lora_config is not None:
            raise NoTarget("FORCE_DETERMINISTIC=1 does not support LoRA adapters.")
        if online_eplb:
            raise NoTarget("FORCE_DETERMINISTIC=1 does not support online expert placement.")
        if lb is not None and lb.num_slots is not None and lb.num_slots > cfg.n_routed_experts:
            raise NoTarget(
                "FORCE_DETERMINISTIC=1 does not support replicated expert placement slots."
            )
    media = bool(getattr(cfg, "media_config", None))
    if llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE:
        if media and not llm_args.disable_mm_encoder and mapping.pp_size > 1:
            raise NoTarget(
                "Breakable prefill CUDA graphs support multimodal encoders only with a single "
                "pipeline stage; set disable_mm_encoder=True or prefill_cuda_graph_backend='disabled'."
            )
        if online_eplb:
            raise NoTarget(
                "Breakable prefill CUDA graphs do not support online expert placement; "
                "graph replay runs captured EPLB waits outside Python forward_scope tracking."
            )
        if model_config.lora_config is not None:
            raise NoTarget(
                "Breakable prefill CUDA graphs do not support LoRA adapters; captured graph "
                "buckets omit per-request LoRA projections."
            )
        if force_deterministic:
            raise NoTarget("FORCE_DETERMINISTIC=1 does not support breakable prefill CUDA graphs.")
    if online_eplb:
        if mapping.moe_tp_size > 1:
            raise NoTarget(
                "Nemotron Shortcut supports online expert placement only at "
                "moe_tensor_parallel_size=1: the node's host expert copies hold whole experts."
            )
        if llm_args.load_format != LoadFormat.AUTO:
            load_format = getattr(llm_args.load_format, "name", llm_args.load_format)
            raise NoTarget(
                "Online expert placement requires host copies read from the checkpoint, "
                f"which load_format={load_format} does not provide; use load_format=AUTO "
                "or static placement."
            )
        checkpoint_format = getattr(llm_args, "checkpoint_format", None)
        if str(checkpoint_format or "").upper() == "MX":
            raise NoTarget(
                "Online expert placement requires host copies read from the checkpoint, "
                "which checkpoint_format=MX skips when preloading weights; disable "
                "ModelExpress or use static placement."
            )
    tp = 1 if mapping.enable_attention_dp else mapping.tp_size
    if (
        cfg.num_attention_heads % tp
        or cfg.vocab_size % tp
        or cfg.gdp_num_heads % tp
        or cfg.intermediate_size % tp
        or not cfg.moe_shared_expert_intermediate_size
        or cfg.moe_shared_expert_intermediate_size % tp
        or cfg.n_routed_experts % mapping.moe_ep_size
        or cfg.moe_intermediate_size % mapping.moe_tp_size
    ):
        raise NoTarget(
            "The checkpoint dimensions do not divide across the selected parallel groups."
        )
    if (
        not cfg.residual_in_fp32
        or cfg.moe_router_bias_space != "logit"
        or cfg.gdp_g_clamp_value is None
    ):
        raise NoTarget("The decoder requires FP32 streams, logit-space routing and clamped GDP.")
    if "full_attention" in cfg.block_types or "shortcut_moe_attn" not in cfg.block_types:
        raise NoTarget(
            "The decoder requires at least one shortcut_moe_attn block and no standalone full_attention blocks."
        )
    if (
        cfg.gdp_num_heads != cfg.gdp_num_groups
        or cfg.gdp_head_dim > cfg.gdp_key_head_dim
        or cfg.gdp_key_head_dim != 128
        or cfg.gdp_conv_kernel not in (2, 3, 4)
        or cfg.num_key_value_heads != 1
        or cfg.head_dim not in (64, 128, 256)
        or cfg.tie_word_embeddings
        or cfg.mlp_hidden_act != "relu2"
        or not cfg.activation_clamp_value
        or not cfg.wide_residual_learned_retention
        or not cfg.moe_use_norm_before_up_proj
        or cfg.moe_shortcut_post_norm
    ):
        raise NoTarget("The checkpoint has unsupported mixer, residual or expert settings.")
    layout = (
        mapping.tp_size if sm90_bf16_pp2 else mapping.world_size,
        mapping.enable_attention_dp,
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    if media and not llm_args.disable_mm_encoder:
        try:
            check_vision_config(cfg.get_media_config())
        except ValueError as error:
            raise NoTarget(str(error)) from error
    mm_config = model_config.multimodal_config
    if (
        media
        and not llm_args.disable_mm_encoder
        and mm_config is not None
        and mm_config.encoder_data_parallel_size is not None
        and mm_config.encoder_data_parallel_size != mapping.tp_size
    ):
        raise NoTarget(
            "Nemotron Shortcut's replicated vision tower requires "
            "encoder_data_parallel_size == tensor_parallel_size."
        )
    if online_eplb:
        if quant is None:
            raise NoTarget(
                "BF16 online expert placement exceeds single-node host shared-memory capacity; "
                "use static placement (layer_updates_per_iter: 0) or a quantized checkpoint."
            )
        if quant == QuantAlgo.MXFP8 and mapping.enable_attention_dp:
            raise NoTarget(
                "MXFP8 online expert placement does not run with attention DP: the replicated "
                "dense weights with the node's host expert copies exceed GPU or host memory."
            )
        if layout not in _ONLINE_EPLB_LAYOUTS.get((compute_capability, quant), ()):
            raise NoTarget(
                f"Online expert placement is not validated on SM {compute_capability} for "
                f"quant={quant}, layout={layout}."
            )
    if quant is None:
        if compute_capability == (9, 0):
            if layout not in _EIGHT_RANK_TP_LAYOUTS:
                raise NoTarget(f"Unsupported BF16 text decoder mapping: {layout}.")
            if media:
                from .bf16__sm_90__default.multimodal import (
                    ShortcutBf16Sm90ForConditionalGenerationV2,
                )

                return ShortcutBf16Sm90ForConditionalGenerationV2
            from .bf16__sm_90__default.modeling import ShortcutBf16Sm90ForCausalLM

            return ShortcutBf16Sm90ForCausalLM
        allowed = _EIGHT_RANK_BF16_LAYOUTS if admitted_8gpu else _FOUR_RANK_LAYOUTS
        if layout not in allowed:
            raise NoTarget(f"Unsupported BF16 text decoder mapping: {layout}.")
        if media:
            from .bf16__sm_10x__default.multimodal import ShortcutBf16ForConditionalGenerationV2

            return ShortcutBf16ForConditionalGenerationV2
        from .bf16__sm_10x__default.modeling import ShortcutBf16ForCausalLM

        return ShortcutBf16ForCausalLM
    if quant == QuantAlgo.MXFP8:
        recipe = model_config.quant_config
        if "group_size" in recipe.model_fields_set and recipe.group_size not in (None, 32):
            raise NoTarget("The MXFP8 text decoder requires 32-element scale blocks.")
        if compute_capability == (9, 0):
            if layout not in _SM90_QUANTIZED_LAYOUTS:
                raise NoTarget(f"Unsupported MXFP8 text decoder mapping: {layout}.")
            from .mxfp8__sm_90__default.weights import plan_weights

            try:
                plan_weights(model_config)
            except ValueError as error:
                raise NoTarget(str(error)) from error
            if media:
                from .mxfp8__sm_90__default.multimodal import (
                    ShortcutMxfp8Sm90ForConditionalGenerationV2,
                )

                return ShortcutMxfp8Sm90ForConditionalGenerationV2
            from .mxfp8__sm_90__default.modeling import ShortcutMxfp8Sm90ForCausalLM

            return ShortcutMxfp8Sm90ForCausalLM
        if layout not in _QUANTIZED_LAYOUTS or mapping.world_size == 1:
            raise NoTarget(f"Unsupported MXFP8 text decoder mapping: {layout}.")
        from .mxfp8__sm_10x__default.weights import plan_weights

        try:
            plan_weights(model_config)
        except ValueError as error:
            raise NoTarget(str(error)) from error
        if media:
            from .mxfp8__sm_10x__default.multimodal import ShortcutMxfp8ForConditionalGenerationV2

            return ShortcutMxfp8ForConditionalGenerationV2
        from .mxfp8__sm_10x__default.modeling import ShortcutMxfp8ForCausalLM

        return ShortcutMxfp8ForCausalLM
    if quant == QuantAlgo.MIXED_PRECISION:
        if (
            getattr(model_config, "lm_head_output_dtype", None) is not None
            or getattr(llm_args, "lm_head_output_dtype", "auto") != "auto"
        ):
            raise NoTarget(
                "The mixed-precision FP8 output head does not support explicit lm_head_output_dtype."
            )
        if compute_capability == (9, 0):
            if getattr(model_config, "force_dynamic_quantization", False) or getattr(
                llm_args, "force_dynamic_quantization", False
            ):
                raise NoTarget(
                    "The SM90 mixed-precision decoder uses calibrated static FP8 scales and does "
                    "not support force_dynamic_quantization=True."
                )
            if layout not in _SM90_QUANTIZED_LAYOUTS:
                raise NoTarget(f"Unsupported mixed-precision text decoder mapping: {layout}.")
            from .nvfp4__sm_90__default.weights import plan_weights

            try:
                plan_weights(model_config)
            except ValueError as error:
                raise NoTarget(str(error)) from error
            if media:
                from .nvfp4__sm_90__default.multimodal import (
                    ShortcutNvfp4Sm90ForConditionalGenerationV2,
                )

                return ShortcutNvfp4Sm90ForConditionalGenerationV2
            from .nvfp4__sm_90__default.modeling import ShortcutNvfp4Sm90ForCausalLM

            return ShortcutNvfp4Sm90ForCausalLM
        if layout not in _QUANTIZED_LAYOUTS:
            raise NoTarget(f"Unsupported mixed-precision text decoder mapping: {layout}.")
        from .nvfp4__sm_10x__default.weights import plan_weights

        try:
            plan_weights(model_config)
        except ValueError as error:
            raise NoTarget(str(error)) from error
        if media:
            from .nvfp4__sm_10x__default.multimodal import ShortcutNvfp4ForConditionalGenerationV2

            return ShortcutNvfp4ForConditionalGenerationV2
        from .nvfp4__sm_10x__default.modeling import ShortcutNvfp4ForCausalLM

        return ShortcutNvfp4ForCausalLM
    raise NoTarget(f"Unsupported checkpoint precision: {quant}.")


@input_processor_for(NemotronShortcutTextConfig.causal_lm_architecture)
def input_processor(config: Any) -> type | None:
    if not config.media_config:
        return None
    # Importing the module registers the image and video placeholders.
    from .multimodal import ShortcutInputProcessor

    return ShortcutInputProcessor


@recurrent_state_dtypes(
    NemotronShortcutTextConfig.model_type,
    NemotronShortcutTextConfig.media_model_type,
    architectures=(NemotronShortcutTextConfig.causal_lm_architecture,),
)
def recurrent_state_dtype(
    pretrained_config: Any, requested_dtype: torch.dtype | None, stochastic_rounding: bool
) -> torch.dtype:
    """Use the requested or checkpoint cache dtype, defaulting to GDP's FP32 accumulation dtype."""
    from tensorrt_llm._torch.pyexecutor.config_utils import resolve_ssm_cache_dtype

    return requested_dtype or resolve_ssm_cache_dtype(pretrained_config) or torch.float32


@recurrent_state_specs(NemotronShortcutTextConfig.causal_lm_architecture)
def recurrent_state_spec(config: Any, *, quant_config: Any = None) -> Any:
    from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
        get_nemotron_shortcut_cache_params,
    )
    from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params

    params = get_nemotron_shortcut_cache_params(config, quant_config=quant_config)
    # The convolution plane packs more sections than the two shared orders describe.
    return recurrent_state_spec_from_mamba_params(
        params, conv_sections=tuple(config.gdp_conv_section_widths)
    )


@recurrent_kv_cache_managers(NemotronShortcutTextConfig.causal_lm_architecture)
def recurrent_kv_cache_manager(config: Any) -> type:
    from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
        NemotronShortcutCacheManager,
    )

    return NemotronShortcutCacheManager
