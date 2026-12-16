# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Beam family routing: which ModelingV2 target serves a ``BeamForCausalLM`` deployment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from tensorrt_llm.quantization.modelopt_config import (
    canonicalize_quant_algo,
    read_modelopt_quant_config,
)

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes
from ._constants import SM, SUPPORTED_CONFIG, WORLD_SIZE
from .full_model_nvfp4__sm_103__tp4.limits import MAX_NUM_TOKENS

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

#: Proposals per DFlash draft block the target verifies: the drafter's serving block of eight
#: rows (the pending token and seven proposals), the largest verification width the target's
#: attention op is measured at.
DFLASH_MAX_DRAFT_LEN = 7


def _quant_algo(pretrained_config: PretrainedConfig | None) -> str | None:
    quant = getattr(pretrained_config, "quantization_config", None)
    if isinstance(quant, dict):
        if "quantization" in quant or "quant_method" in quant or "producer" in quant:
            return read_modelopt_quant_config(quant).get("quant_algo")
        return canonicalize_quant_algo(quant.get("quant_algo"))
    return canonicalize_quant_algo(getattr(quant, "quant_algo", None))


def speculation_refusal(spec_config: Any, llm_args: Optional[Any] = None) -> Optional[str]:
    """Why the Beam target cannot run ``spec_config``, or None when it can.

    The one speculative mode is DFlash with a separate drafter checkpoint, the TRTLLM draft
    attention backend (the drafter's context in its paged KV-cache layers), a fixed
    draft length of ``DFLASH_MAX_DRAFT_LEN`` and strict greedy verification (no rejection
    sampling, no draft-length schedule). The engine must run it eagerly: the overlap
    scheduler would hand the target device-corrected positions and KV lengths its host-side
    step check cannot state.
    """
    if spec_config is None:
        return None
    mode = getattr(spec_config, "spec_dec_mode", None)
    if mode is None or not mode.is_dflash():
        return f"speculative decoding {type(spec_config).__name__} is not DFlash"
    reasons = []
    if spec_config.speculative_model is None:
        reasons.append("DFlash needs its drafter checkpoint (speculative_model)")
    if spec_config.attention_backend != "TRTLLM":
        reasons.append(
            f"DFlash attention_backend {spec_config.attention_backend!r}; the drafter's context "
            "lives in paged KV-cache layers, which only the TRTLLM backend reads"
        )
    if spec_config.max_draft_len != DFLASH_MAX_DRAFT_LEN:
        reasons.append(
            f"DFlash max_draft_len {spec_config.max_draft_len}, not {DFLASH_MAX_DRAFT_LEN}"
        )
    if spec_config.draft_len_schedule:
        reasons.append("a DFlash draft_len_schedule changes the verification width per step")
    if spec_config.use_rejection_sampling:
        reasons.append("DFlash rejection sampling; verification is strict greedy")
    if llm_args is not None and not getattr(llm_args, "disable_overlap_scheduler", True):
        reasons.append("the overlap scheduler with DFlash")
    return "; ".join(reasons) or None


def engine_refusal(llm_args: Optional[Any], spec_config: Optional[Any] = None) -> Optional[str]:
    """Report all unsupported scheduling options and token budgets for this eager target.

    CUDA graphs and overlap scheduling are unsupported by this target's host-synchronizing
    expert provider. The per-step token budget must lie in ``[1, MAX_NUM_TOKENS]``.
    """
    if llm_args is None:
        return None
    reasons = []
    if getattr(llm_args, "cuda_graph_config", None) is not None:
        reasons.append("CUDA graphs are not supported by this eager Beam target")
    if getattr(llm_args, "torch_compile_config", None) is not None:
        reasons.append("torch_compile_config must be None for this eager Beam target")
    prefill_backend = getattr(llm_args, "prefill_cuda_graph_backend", "disabled")
    if getattr(prefill_backend, "value", prefill_backend) != "disabled":
        reasons.append("prefill_cuda_graph_backend must be disabled for this eager Beam target")
    if not getattr(llm_args, "disable_overlap_scheduler", True):
        reasons.append("the overlap scheduler is not supported by this eager Beam target")
    load_format = getattr(llm_args, "load_format", "auto")
    if str(getattr(load_format, "name", load_format)).lower() != "auto":
        reasons.append("load_format must be auto")
    if getattr(llm_args, "max_beam_width", 1) not in (None, 1):
        reasons.append("beam search is not supported; max_beam_width must be 1")
    if getattr(llm_args, "attn_backend", "TRTLLM") != "TRTLLM":
        reasons.append("attn_backend must be TRTLLM")
    for field in ("lora_config", "kv_connector_config", "cache_transceiver_config"):
        if getattr(llm_args, field, None) is not None:
            reasons.append(f"{field} is not supported by this Beam target")
    if getattr(llm_args, "enable_return_routed_experts", False):
        reasons.append("returning routed experts is not supported")
    cache = getattr(llm_args, "kv_cache_config", None)
    paged_context = (
        getattr(llm_args, "enable_chunked_prefill", False)
        or getattr(cache, "enable_block_reuse", True)
        or spec_config is not None
    )
    page_size = getattr(cache, "tokens_per_block", 32)
    if paged_context and page_size != 32:
        reasons.append(
            "kv_cache_config.tokens_per_block must be 32 for Beam paged-context attention"
        )
    max_tokens = getattr(llm_args, "max_num_tokens", MAX_NUM_TOKENS)
    if max_tokens is None:
        reasons.append(f"max_num_tokens must be explicitly set in [1, {MAX_NUM_TOKENS}], not None")
    elif not 1 <= max_tokens <= MAX_NUM_TOKENS:
        reasons.append(f"max_num_tokens {max_tokens} is outside [1, {MAX_NUM_TOKENS}]")
    return "; ".join(reasons) or None


def _fp8_drafter_refusal(drafter: dict, scales: dict) -> Optional[str]:
    """Check Beam's DFlash2 checkpoint before allocating the target or drafter."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.config_utils import (
        dflash_attention_mask_args,
        dflash_fp8_window_refusal,
        dflash_swa_windows,
    )
    from tensorrt_llm.llmapi.llm_args import is_lilicorr_checkpoint

    from .full_model_nvfp4__sm_103__tp4.weights import validate_scale_count

    count = drafter.get("num_hidden_layers")
    if type(count) is not int or count < 1:
        return "FP8 draft KV needs a positive num_hidden_layers"
    validate_scale_count(scales, "draft", count)
    config = SimpleNamespace(**drafter)
    arches = drafter.get("architectures") or []
    lilicorr = is_lilicorr_checkpoint(arches, config.dflash_config)
    laguna = any("Laguna" in arch for arch in arches)
    windows = []
    for i, swa in enumerate(dflash_swa_windows(config, config.dflash_config)):
        causal, window = dflash_attention_mask_args(
            config, i, is_dflash2=True, uses_lilicorr=lilicorr, sliding_layers_causal=laguna
        )
        windows.append((causal, window if swa == (-1, -1) else swa))
    return dflash_fp8_window_refusal(windows)


def checkpoint_refusal(
    pretrained_config: Any, spec_config: Optional[Any], *, scales: dict | None
) -> Optional[str]:
    """Why the target's construction would refuse this checkpoint or its drafter, or None.

    Runs the target's own validators on the files its construction reads: the checkpoint's
    ``config.json`` and NVFP4 recipe (``layout.check_checkpoint``) and, with DFlash, the
    drafter's ``config.json`` against them (``layout.check_drafter_config``). Pure file reads;
    nothing is allocated.
    """
    from .full_model_nvfp4__sm_103__tp4 import layout

    try:
        config = layout.check_checkpoint(layout.checkpoint_dir_of(pretrained_config))
        if spec_config is not None:
            drafter = layout.read_config(spec_config.speculative_model)
            # Unset capture layers resolve from the drafter checkpoint, as the runtime
            # resolves them (DFlashDecodingConfig.resolve_from_checkpoint).
            layers = spec_config.target_layer_ids
            if layers is None:
                layers = (drafter.get("dflash_config") or {}).get("target_layer_ids")
            layout.check_drafter_config(drafter, config, layers)
            if scales is not None:
                return _fp8_drafter_refusal(drafter, scales)
    except (ValueError, NotImplementedError) as exc:
        return str(exc)
    return None


@routes("BeamForCausalLM", has_builtin=False)
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    The one target is the 52-layer NVFP4-expert checkpoint on four sm_103 ranks: attention
    TP4, MoE TP4/EP1, PP1, a BF16 or FP8 KV cache, no attention data parallelism, without
    speculative decoding or with the DFlash drafter ``speculation_refusal`` admits.
    ``kv_cache_quant_algo`` is the effective engine setting, including runtime overrides; an
    FP8 cache holds the target's and the drafter's K/V with per-layer scales from the
    calibration file. No other engine choice in ``model_config`` or ``llm_args`` selects a
    different target.
    """
    from tensorrt_llm.quantization.mode import QuantAlgo

    pretrained_config = model_config.pretrained_config
    mapping = model_config.mapping
    spec_config = model_config.spec_config
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    shape = (
        pretrained_config.num_hidden_layers,
        pretrained_config.hidden_size,
        getattr(pretrained_config, "num_experts", None),
    )
    layout = (
        mapping.world_size,
        mapping.tp_size,
        mapping.pp_size,
        mapping.moe_tp_size,
        mapping.moe_ep_size,
        bool(mapping.enable_attention_dp),
    )
    try:
        quant_algo = _quant_algo(pretrained_config)
    except ValueError as exc:
        raise NoTarget(str(exc)) from exc
    if quant_algo is None:
        algo = getattr(model_config.quant_config, "quant_algo", None)
        quant_algo = getattr(algo, "value", algo)
    matches_deployment = (
        compute_capability == SM
        and shape
        == tuple(
            SUPPORTED_CONFIG[key] for key in ("num_hidden_layers", "hidden_size", "num_experts")
        )
        and layout == (WORLD_SIZE, WORLD_SIZE, 1, WORLD_SIZE, 1, False)
        and quant_algo == "NVFP4"
        and kv_cache_quant_algo in (None, QuantAlgo.FP8)
    )
    speculation = engine = refusal = None
    if matches_deployment:
        speculation = speculation_refusal(spec_config, llm_args)
        engine = engine_refusal(llm_args, spec_config)

    if matches_deployment and speculation is None and engine is None:
        from .full_model_nvfp4__sm_103__tp4.weights import (
            resolve_kv_cache_scales,
            validate_scale_selection,
        )

        if getattr(llm_args, "checkpoint_loader", None) is not None or getattr(
            llm_args, "checkpoint_format", None
        ) not in (None, "HF"):
            raise NoTarget("Beam uses load_checkpoint with the default HF checkpoint format")
        fp8 = kv_cache_quant_algo == QuantAlgo.FP8
        try:
            table = resolve_kv_cache_scales(getattr(llm_args, "beam_kv_cache_scale_file", None))
            validate_scale_selection(table, fp8=fp8, has_drafter=spec_config is not None)
        except ValueError as exc:
            raise NoTarget(str(exc)) from exc
        refusal = checkpoint_refusal(pretrained_config, spec_config, scales=table)
        if refusal is None:
            from .full_model_nvfp4__sm_103__tp4.modeling import ModelingV2BeamFullModelNvfp4Sm103Tp4

            # Carry the exact table validated here into the model-owned load on each rank.
            model_config.extra_attrs["beam_kv_cache_scales"] = table
            return ModelingV2BeamFullModelNvfp4Sm103Tp4

    raise NoTarget(
        f"{f'the checkpoint is not one the target computes: {refusal}; ' if refusal else ''}"
        f"compute capability {compute_capability}, config shape {shape}, quantization "
        f"{quant_algo}, layout (world, tp, pp, moe_tp, moe_ep, attention_dp) {layout}, "
        f"speculative decoding {type(spec_config).__name__ if spec_config is not None else 'off'}"
        f"{f' ({speculation})' if speculation else ''}; "
        f"KV cache {kv_cache_quant_algo or 'bf16'}; "
        f"{f'{engine}; ' if engine else ''}"
        "use modeling_v2='require' with the supported Beam target: the 52-layer NVFP4 "
        "checkpoint on sm103, attention TP4, MoE "
        f"TP4/EP1, PP1, with a BF16 or FP8 KV cache and without attention DP, at most {MAX_NUM_TOKENS} "
        "tokens per engine step, with speculative decoding "
        f"off or DFlash (TRTLLM draft attention, max_draft_len {DFLASH_MAX_DRAFT_LEN}, strict "
        "greedy verification, no overlap scheduler)"
    )
