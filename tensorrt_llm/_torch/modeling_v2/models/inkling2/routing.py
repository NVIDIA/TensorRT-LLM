# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where an Inkling2ForConditionalGeneration config lands. Read this file and you know.

There is no built-in implementation of this architecture, so a deployment this route declines
fails in `auto` and `require` alike, with the reason `NoTarget` states.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Optional, Tuple

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes
from .config import (
    ExpertFormat,
    InklingDims,
    expert_formats_from_quant_config,
    read_hf_quant_config,
    text_config_of,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

#: sm_103: GB300, on which the target was validated, and B300.
_SMS = frozenset({(10, 3)})
#: Inkling-2-Small's text decoder: layers, hidden width, routed experts.
_SMALL = (48, 4608, 384)
_SHAPE_FIELDS = ("num_hidden_layers", "hidden_size", "n_routed_experts")
#: The longest context the model's vLLM and SGLang recipes verify on one tray (TP4); the release
#: supports 1,048,576 tokens on two trays.
MAX_SEQ_LEN = 262144
#: Inkling-2-Small's attention window per layer: 1024 tokens, full context on every sixth layer.
_SMALL_WINDOWS = tuple(None if layer % 6 == 5 else 1024 for layer in range(48))
#: The released checkpoint's expert format per layer: NVFP4 in layers 0-39, MXFP8 in 40-47.
_SMALL_EXPERT_FORMATS = (ExpertFormat.NVFP4,) * 40 + (ExpertFormat.MXFP8,) * 8
#: Environment variables that request deterministic MoE finalize.
_MOE_DETERMINISM_ENV = ("FORCE_DETERMINISTIC", "FORCE_MOE_KERNEL_DETERMINISTIC")

#: A window per layer; None is the whole context.
Windows = Tuple[Optional[int], ...]


def _windows(
    model_config: ModelConfig, llm_args: TorchLlmArgs, text: Any
) -> Tuple[Optional[Windows], Optional[Windows], Optional[Windows], Optional[str]]:
    """Each layer's window as the model applies it, as the KV cache keeps it, and as released.

    None is the whole context, and so is a window of at least `max_seq_len`. The KV cache takes an
    explicit `kv_cache_config.max_attention_window` as given, and otherwise derives its windows from
    the top-level config as `get_layer_attention_window` does; the model reads the text config. A
    field changed after loading, or an explicit cache window, can leave the two apart. The last
    element is the error that kept a window from being read, if one did.
    """
    from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        _resolve_v2_max_attention_window_vec,
    )

    try:
        dims = InklingDims.from_config(text)
    except (AttributeError, TypeError, ValueError) as error:
        # A config without Inkling 2's fields fails the shape and window facts instead.
        return None, None, None, str(error)
    max_seq_len = llm_args.max_seq_len or MAX_SEQ_LEN
    layers = list(range(dims.num_layers))

    def span(window: Optional[int]) -> Optional[int]:
        return None if window is None or window >= max_seq_len else window

    model = tuple(span(None if dims.is_global(layer) else dims.sliding_window) for layer in layers)
    explicit = llm_args.kv_cache_config.max_attention_window
    try:
        if explicit is not None:
            # The manager's own resolution of an explicit window pattern into per-layer windows.
            cache = _resolve_v2_max_attention_window_vec(explicit, max_seq_len, layers)
        else:
            cfg = model_config.pretrained_config
            cache = [get_layer_attention_window(cfg, layer) for layer in layers]
    except (NotImplementedError, ValueError) as error:
        return model, None, None, str(error)
    released = tuple(map(span, _SMALL_WINDOWS))
    return model, tuple(span(window) for window in cache), released, None


def _expert_formats(pretrained_config: Any, text: Any) -> Tuple[bool, Optional[str]]:
    """Whether the checkpoint's experts have the release's formats, and why not, if reading failed.

    The formats are read as the target reads them: from `hf_quant_config.json` in the directory
    the config was loaded from. Without that file the target refuses to build, naming it.
    """
    num_layers = getattr(text, "num_hidden_layers", None)
    if num_layers is None:
        # The shape fact names the missing field.
        return True, None
    try:
        hf_quant_config = read_hf_quant_config(getattr(pretrained_config, "_name_or_path", None))
        if hf_quant_config is None:
            return True, None
        formats = expert_formats_from_quant_config(hf_quant_config, int(num_layers))
    except (AttributeError, OSError, TypeError, ValueError) as error:
        return False, str(error)
    return formats == _SMALL_EXPERT_FORMATS, None


def _moe_deterministic_requested(model_config: ModelConfig, llm_args: TorchLlmArgs) -> bool:
    """Return whether this deployment requires deterministic MoE finalize."""
    if model_config.moe_disable_finalize_fusion or llm_args.moe_config.disable_finalize_fusion:
        return True
    overrides = llm_args.env_overrides or {}
    return any(
        (str(overrides[name]) if name in overrides else os.environ.get(name, "0")) == "1"
        for name in _MOE_DETERMINISM_ENV
    )


@routes("Inkling2ForConditionalGeneration", has_builtin=False)
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise `NoTarget` saying why none fits."""
    from tensorrt_llm._torch.pyexecutor._util import is_disagg_enabled

    cfg = model_config.pretrained_config
    text = text_config_of(cfg)
    mapping = model_config.mapping
    # A config that lacks a field fails the shape fact rather than raising.
    shape = tuple(getattr(text, name, None) for name in _SHAPE_FIELDS)
    layout = (mapping.world_size, mapping.tp_size, mapping.moe_ep_size, mapping.moe_tp_size)
    kv_cache_config = llm_args.kv_cache_config
    model_windows, cache_windows, small_windows, windows_error = _windows(
        model_config, llm_args, text
    )
    released_windows = small_windows is not None and model_windows == cache_windows == small_windows
    windows_fact = (
        "Inkling-2-Small's attention windows (1024 tokens, full context on layers 5, 11, ..., 47), "
        "the same in the model and in the KV cache"
    )
    if windows_error is not None:
        windows_fact += f" (reading them failed: {windows_error})"
    formats_match, formats_error = _expert_formats(cfg, text)
    formats_fact = "the released expert formats (NVFP4 in layers 0-39, MXFP8 in 40-47)"
    if formats_error is not None:
        formats_fact += f" (reading them failed: {formats_error})"
    pool_ratio = kv_cache_config.pool_ratio
    window_kinds = len(set(cache_windows if cache_windows is not None else _SMALL_WINDOWS))
    facts = {
        "an sm_103 GPU (GB300, B300)": compute_capability in _SMS,
        "Inkling-2-Small's shape (48 layers, hidden 4608, 384 experts)": shape == _SMALL,
        formats_fact: formats_match,
        "attention TP4 with MoE EP4 on 4 ranks": layout == (4, 4, 4, 1),
        "no pipeline, context or attention-data parallelism": mapping.pp_size == 1
        and mapping.cp_size == 1
        and not mapping.enable_attention_dp,
        # The loader takes no explicit unquantized KV dtype, so `auto` is the only way to BF16.
        "a BF16 KV cache (kv_cache_config.dtype auto on a checkpoint without KV quantization)": (
            engine_kv_cache_quant_algo(model_config, llm_args) is None
        ),
        "KV cache manager V2 (use_kv_cache_manager_v2 true, not auto)": (
            kv_cache_config.use_kv_cache_manager_v2 is True
        ),
        "no KV cache block reuse (the convolution windows are not cached)": not kv_cache_config.enable_block_reuse,
        "no SWA scratch reuse (the page tables do not map scratch slots)": not kv_cache_config.enable_swa_scratch_reuse,
        windows_fact: released_windows,
        # Otherwise the manager keeps the whole context on every layer instead of the windows.
        f"a kv_cache_config.pool_ratio with one entry per attention window ({window_kinds}), if set": (
            pool_ratio is None or len(pool_ratio) == window_kinds
        ),
        # The context rank would hand over KV pages without the windows.
        "no disaggregated serving (the convolution windows are not transferred)": not is_disagg_enabled(
            llm_args.cache_transceiver_config
        ),
        # A connector would load KV pages for a prefix whose convolution windows were never run.
        "no KV cache connector (kv_connector_config unset)": llm_args.kv_connector_config is None,
        "no chunked prefill": not llm_args.enable_chunked_prefill,
        "no CUDA graphs (the forward runs eagerly)": llm_args.cuda_graph_config is None,
        "no prefill CUDA graphs (prefill_cuda_graph_backend disabled)": (
            llm_args.prefill_cuda_graph_backend == "disabled"
        ),
        "no torch.compile (torch_compile_config unset)": llm_args.torch_compile_config is None,
        "the overlap scheduler off": bool(llm_args.disable_overlap_scheduler),
        "no speculative decoding": model_config.spec_config is None,
        # The target's attention kernels are dense: they would ignore an algorithm that keeps the dense
        # KV cache (skip_softmax), and any other brings a KV cache manager the target does not build.
        "no sparse attention (sparse_attention_config unset)": (
            model_config.sparse_attention_config is None
        ),
        "no beam search (max_beam_width 1)": (llm_args.max_beam_width or 1) == 1,
        "no LoRA (lora_config unset)": llm_args.lora_config is None,
        "no routed experts in the output (enable_return_routed_experts off)": (
            not llm_args.enable_return_routed_experts
        ),
        "no deterministic MoE finalize (moe_disable_finalize_fusion / FORCE_DETERMINISTIC / "
        "FORCE_MOE_KERNEL_DETERMINISTIC off; expert kernels reduce with atomics)": (
            not _moe_deterministic_requested(model_config, llm_args)
        ),
        f"an explicit max_seq_len of at most {MAX_SEQ_LEN}": 0
        < (llm_args.max_seq_len or 0)
        <= MAX_SEQ_LEN,
    }
    unmet = [fact for fact, holds in facts.items() if not holds]
    if not unmet:
        from .inkling_2_small_nvfp4__sm_103__tep4.modeling import (
            ModelingV2Inkling2SmallNvfp4Sm103Tep4,
        )

        return ModelingV2Inkling2SmallNvfp4Sm103Tep4
    raise NoTarget(
        "the inkling2 target is Inkling-2-Small on sm_103 (validated on GB300) with attention TP4 "
        f"and MoE EP4, text only and eager; this deployment lacks: {'; '.join(unmet)} (compute "
        f"capability {compute_capability}, shape {shape}, world {mapping.world_size} tp "
        f"{mapping.tp_size} moe_ep {mapping.moe_ep_size} moe_tp {mapping.moe_tp_size})"
    )
