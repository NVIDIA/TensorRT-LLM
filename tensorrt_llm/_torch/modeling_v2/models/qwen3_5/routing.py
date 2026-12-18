# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing for Qwen3_5ForConditionalGeneration.

`route` compares the facts that fix which code runs against the one deployment the
target was written for, and raises `NoTarget` stating them otherwise (`auto` falls
back to the built-in implementation; `require` raises). Shape criteria are read off
`text_config`: the dense Qwen3.5 text tower is what the target implements. It serves
text only and refuses a request carrying images or video, which needs
`modeling_v2='off'`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Tuple

import torch

from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp4_utils import nvfp4_scaling_vector_size

from ..._router_index import (
    NoTarget,
    _modeling_v2_set_explicitly,
    engine_kv_cache_quant_algo,
    routes,
)
from .qwen3_5_27b_fp8__sm_120__tp4 import claim as _fp8_tp4_claim
from .qwen3_5_27b_fp8__sm_120__tp4.options import OPTIONS_KEY as _FP8_TP4_OPTIONS_KEY
from .qwen3_5_27b_fp8__sm_120__tp4.options import options_of as _fp8_tp4_options_of

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

# (layers, hidden, MLP intermediate, attention heads, KV heads, head dim, linear key
# heads, linear value heads, linear key head dim, linear value head dim, conv width,
# full-attention interval, vocab). Shape-sniffing also matches fine-tunes; the
# accuracy gate pins identity.
_TEXT_SHAPE = (64, 5120, 17408, 24, 4, 256, 16, 48, 128, 128, 4, 4, 248320)

# The recurrent-state pool the target reads and writes: int16 row codes with one fp32
# scale per row, in an int8-typed pool (`kv_cache_config.mamba_ssm_cache_dtype="int8"`).
_SSM_STATE_DTYPES = (torch.int8,)

# Elements per NVFP4 scale block that the target's weights and kernels read.
_NVFP4_GROUP_SIZE = 16

# Which quantization each module group of the MIXED_PRECISION export carries.
_MODULE_ALGOS = (
    (("self_attn.", "linear_attn."), QuantAlgo.FP8),
    ((".mlp.", "lm_head"), QuantAlgo.NVFP4),
)


class EngineChoices(NamedTuple):
    """Engine choices that fix which code the target runs but are not in the checkpoint's
    config, as the engine will resolve them."""

    torch_dtype: torch.dtype  # the dtype the engine runs the model in
    mamba_ssm_cache_dtype: torch.dtype  # the recurrent-state cache's dtype
    prefill_cuda_graph_backend: str  # `prefill_cuda_graph_backend`: disabled, piecewise, breakable


def engine_choices(model_config: ModelConfig, llm_args: TorchLlmArgs) -> EngineChoices:
    # Imported on the claimed branch only, as the target is.
    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    return EngineChoices(
        torch_dtype=model_config.torch_dtype,
        mamba_ssm_cache_dtype=effective_mamba_ssm_cache_dtype(
            model_config, llm_args.kv_cache_config.mamba_ssm_cache_dtype
        ),
        prefill_cuda_graph_backend=str(llm_args.prefill_cuda_graph_backend.value),
    )


def _check_runtime(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """Decline engine features the target does not implement, so ``auto`` falls back."""
    sparse = model_config.sparse_attention_config or llm_args.sparse_attention_config
    if sparse is not None:
        raise NoTarget(
            f"sparse_attention_config (algorithm {getattr(sparse, 'algorithm', None)!r}); the "
            "target's attention kernels run dense attention only"
        )
    window = getattr(llm_args.kv_cache_compression_config, "mixed_precision_high_window", None)
    if window is not None:
        raise NoTarget(
            f"kv_cache_compression_config.mixed_precision_first_n/last_n={window} (the cold-page "
            "first/last-N window); the target's attention does not copy each step's K/V into the "
            "history pages (mixed_precision_kv_staging)"
        )
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget(
            f"attn_backend={llm_args.attn_backend!r}; the target's attention reads "
            "TrtllmAttentionMetadata (attn_backend='TRTLLM')"
        )
    if llm_args.lora_config is not None:
        raise NoTarget("LoRA is configured; the target implements no LoRA")
    if (llm_args.max_beam_width or 1) > 1:
        raise NoTarget(
            f"max_beam_width={llm_args.max_beam_width}; the target implements no beam search"
        )
    if model_config.mapping.enable_attention_dp:
        raise NoTarget("enable_attention_dp; the target is one tp1 rank without attention DP")
    transceiver = llm_args.cache_transceiver_config
    if transceiver is not None and transceiver.backend is not None:
        raise NoTarget(
            "disaggregated serving (cache_transceiver_config.backend is set); the target's "
            "recurrent-state pool is not transferable"
        )
    windows = llm_args.kv_cache_config.max_attention_window
    if windows:
        text = model_config.pretrained_config.text_config
        max_seq_len = llm_args.max_seq_len or getattr(text, "max_position_embeddings", None)
        if max_seq_len is None or min(windows) < max_seq_len:
            raise NoTarget(
                f"max_attention_window={list(windows)} below max_seq_len={max_seq_len}; the "
                "target's attention runs full context only"
            )
    if llm_args.kv_cache_config.use_kv_cache_manager_v2 is False:
        raise NoTarget(
            "use_kv_cache_manager_v2=False; the target's recurrent-state pool exists only on "
            "the V2 hybrid cache manager"
        )


def _check_engine(kv_cache_quant_algo, engine: EngineChoices) -> None:
    """Decline what the target's constructor or first forward would refuse.

    Without this ``auto`` claims the deployment and then fails mid-build instead of
    falling back to the built-in implementation.
    """
    if kv_cache_quant_algo != QuantAlgo.FP8:
        raise NoTarget(
            f"a {kv_cache_quant_algo or 'bf16'} KV cache; the target's attention kernels read "
            "an fp8-e4m3 pool (kv_cache_config.dtype='fp8')"
        )
    if engine.torch_dtype != torch.bfloat16:
        raise NoTarget(f"the engine runs the model in {engine.torch_dtype}; the target is bf16")
    if engine.mamba_ssm_cache_dtype not in _SSM_STATE_DTYPES:
        raise NoTarget(
            f"a {engine.mamba_ssm_cache_dtype} recurrent-state cache; the target's Gated-DeltaNet "
            "kernels read an int8-typed pool (kv_cache_config.mamba_ssm_cache_dtype='int8')"
        )
    if engine.prefill_cuda_graph_backend != "disabled":
        raise NoTarget(
            f"prefill_cuda_graph_backend={engine.prefill_cuda_graph_backend!r}; the target runs "
            "steps with context rows eagerly"
        )


def _mixed_precision_recipe(model_config: ModelConfig) -> bool:
    """FP8 per-tensor attention and Gated-DeltaNet projections, NVFP4 MLP and lm_head: the
    ModelOpt MIXED_PRECISION export the target's weights.py reads."""
    quant_config = model_config.quant_config
    if quant_config is None or quant_config.quant_algo != QuantAlgo.MIXED_PRECISION:
        return False
    seen = set()
    for name, cfg in (model_config.quant_config_dict or {}).items():
        algo = getattr(cfg, "quant_algo", None)
        if algo is None:
            continue
        for patterns, want in _MODULE_ALGOS:
            if any(p in name for p in patterns):
                if algo != want:
                    return False
                seen.add(want)
                break
        else:
            return False
    return seen == {QuantAlgo.FP8, QuantAlgo.NVFP4}


def _check_nvfp4_group_size(model_config: ModelConfig) -> None:
    """The NVFP4 modules' scale blocks are 16 elements wide: weights.py and every NVFP4
    kernel of the target read one E4M3 scale per 16 values."""
    for name, cfg in (model_config.quant_config_dict or {}).items():
        if getattr(cfg, "quant_algo", None) != QuantAlgo.NVFP4:
            continue
        group_size = nvfp4_scaling_vector_size(cfg)
        if group_size != _NVFP4_GROUP_SIZE:
            raise NoTarget(
                f"{name} is NVFP4 with group_size={group_size}; the target reads "
                f"{_NVFP4_GROUP_SIZE}-element NVFP4 scale blocks"
            )


def _check_text_config(text) -> None:
    """What the target's constructor asserts about the text config beyond its shape."""
    if getattr(text, "tie_word_embeddings", True):
        raise NoTarget("tie_word_embeddings; the target loads its own NVFP4 lm_head")
    if getattr(text, "attention_bias", True):
        raise NoTarget(
            f"attention_bias={getattr(text, 'attention_bias', None)}; the target's q/k/v/o "
            "projections carry no bias"
        )
    hidden_act = getattr(text, "hidden_act", None)
    if hidden_act != "silu":
        raise NoTarget(f"hidden_act={hidden_act!r}; the target's MLP is SwiGLU over a silu gate")
    if not getattr(text, "attn_output_gate", True):
        raise NoTarget(
            "attn_output_gate=False; the target's attention applies the sigmoid output gate"
        )


def _check_rope(text) -> None:
    """Unscaled interleaved mRoPE over ``2 * sum(mrope_section)`` rotary dims: the table the
    target builds (`RopeParams.from_config` would apply a scaling factor to it).

    Both ``rope_parameters`` and ``rope_scaling`` are checked when present: the target's
    table reads ``rope_scaling`` first, so a scale in either one would reach it."""
    ropes = [
        rope
        for rope in (getattr(text, "rope_parameters", None), getattr(text, "rope_scaling", None))
        if isinstance(rope, dict)
    ]
    if not ropes:
        raise NoTarget("the text config declares no rope parameters; the target runs mRoPE")
    for rope in ropes:
        kind = rope.get("rope_type", rope.get("type", "default"))
        factor = rope.get("factor")
        if kind not in ("default", "mrope") or (factor is not None and float(factor) != 1.0):
            raise NoTarget(
                f"rope type {kind!r} with factor {factor}; the target runs unscaled "
                "interleaved mRoPE"
            )
        if not rope.get("mrope_interleaved", False):
            raise NoTarget("the rope is not interleaved mRoPE (mrope_interleaved)")
        section = rope.get("mrope_section") or ()
        partial = float(
            rope.get("partial_rotary_factor", getattr(text, "partial_rotary_factor", 1.0))
        )
        if 2 * sum(section) != int(text.head_dim * partial):
            raise NoTarget(
                f"mrope_section {list(section)} does not cover the "
                f"{int(text.head_dim * partial)} rotary dims"
            )


def _check_layer_pattern(text) -> None:
    """Every ``full_attention_interval``-th layer is full attention, the rest Gated-DeltaNet:
    the layout the target's constructor builds."""
    interval = text.full_attention_interval
    expected = [
        "full_attention" if i % interval == interval - 1 else "linear_attention"
        for i in range(text.num_hidden_layers)
    ]
    layer_types = getattr(text, "layer_types", None)
    if layer_types is None:
        raise NoTarget(
            "the text config declares no layer_types; the target builds its layers from it"
        )
    if list(layer_types) != expected:
        raise NoTarget(
            "layer_types is not one full-attention layer per "
            f"{interval} layers ending on full attention"
        )


@routes("Qwen3_5ForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    The target is imported where it is returned, so declining costs no import of
    modeling code. It also declines the engine choices (`EngineChoices`) the target's
    constructor would refuse.
    """
    pretrained_config = model_config.pretrained_config
    mapping = model_config.mapping
    spec_config = model_config.spec_config
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    text = getattr(pretrained_config, "text_config", None)
    if text is None:
        raise NoTarget(
            f"{type(pretrained_config).__name__} carries no text_config; the qwen3_5 target "
            "reads the composite checkpoint's text tower"
        )
    shape = (
        text.num_hidden_layers,
        text.hidden_size,
        text.intermediate_size,
        text.num_attention_heads,
        text.num_key_value_heads,
        text.head_dim,
        text.linear_num_key_heads,
        text.linear_num_value_heads,
        getattr(text, "linear_key_head_dim", None),
        getattr(text, "linear_value_head_dim", None),
        getattr(text, "linear_conv_kernel_dim", None),
        getattr(text, "full_attention_interval", None),
        text.vocab_size,
    )
    recipe = _mixed_precision_recipe(model_config)
    # Read (and validate) the explicit options first: a deployment no target claims must not
    # silently drop them.
    options = _fp8_tp4_options_of(pretrained_config)

    # Qwen3.8-27B-NVFP4 on one RTX PRO 6000 Blackwell (sm120), no speculative decoding.
    if (
        compute_capability == (12, 0)
        and shape == _TEXT_SHAPE
        and recipe
        and mapping.world_size == 1
        and spec_config is None
    ):
        # Decline before the import: importing the target loads its native library.
        if options is not None:
            raise ValueError(
                f"{_FP8_TP4_OPTIONS_KEY} is set but the Qwen3.8-27B-NVFP4 target takes no options; "
                "they apply to the qwen3_5_27b_fp8__sm_120__tp4 target only"
            )
        _check_layer_pattern(text)
        _check_text_config(text)
        _check_rope(text)
        _check_nvfp4_group_size(model_config)
        _check_runtime(model_config, llm_args)
        _check_engine(kv_cache_quant_algo, engine_choices(model_config, llm_args))

        # One line on purpose: the claims suite reads the routed targets off
        # `from .<target>.modeling import <Class>` lines.
        # fmt: off
        # isort: off
        from .qwen3_8_27b_nvfp4__sm_120__tp1.modeling import ModelingV2Qwen3827BNvfp4Sm120Tp1
        # isort: on
        # fmt: on
        return ModelingV2Qwen3827BNvfp4Sm120Tp1

    # Qwen3.5/3.6-27B-FP8 (128x128 block scales) on four sm120 GPUs, tp4, with or without MTP or DFlash.
    # Tuned and measured on RTX PRO 4500. CI runs on RTX PRO 6000, which has the same architecture.
    if (
        compute_capability == (12, 0)
        and shape == _TEXT_SHAPE
        and _fp8_tp4_claim.fp8_block_scales_recipe(model_config)
    ):
        # An explicit request is never dropped silently: bad options raise ValueError, and a
        # deployment the target declines below raises instead of falling back.
        try:
            _fp8_tp4_claim.check_topology(model_config)
            _fp8_tp4_claim.check_speculative(
                spec_config,
                llm_args.max_batch_size,
                mtp_layers=int(getattr(text, "mtp_num_hidden_layers", 0) or 0),
            )
            _check_layer_pattern(text)
            _check_text_config(text)
            _check_rope(text)
            _check_runtime(model_config, llm_args)
            _fp8_tp4_claim.check_engine(model_config, llm_args)
            _fp8_tp4_claim.check_options(options, spec_config, text.vocab_size)
        except NoTarget as why:
            if options is not None:
                raise ValueError(
                    f"{_FP8_TP4_OPTIONS_KEY} is set but the qwen3_5_27b_fp8__sm_120__tp4 "
                    f"target does not claim this deployment: {why}"
                ) from None
            raise
        if options is not None and not _modeling_v2_set_explicitly(llm_args):
            raise ValueError(
                f"{_FP8_TP4_OPTIONS_KEY} needs modeling_v2='auto' or 'require' set explicitly; "
                "the target is otherwise not built"
            )

        # fmt: off
        # isort: off
        from .qwen3_5_27b_fp8__sm_120__tp4.modeling import (
            ModelingV2Qwen3527BFp8Sm120Tp4,
            ModelingV2Qwen3527BFp8Sm120Tp4DFlash,
        )
        # isort: on
        # fmt: on
        if spec_config is not None and spec_config.spec_dec_mode.is_dflash():
            return ModelingV2Qwen3527BFp8Sm120Tp4DFlash
        return ModelingV2Qwen3527BFp8Sm120Tp4

    if options is not None:
        raise ValueError(
            f"{_FP8_TP4_OPTIONS_KEY} is set but no target claims this deployment (compute "
            f"capability {compute_capability}, {mapping.world_size} ranks, "
            f"{'the' if recipe else 'not the'} FP8/NVFP4 MIXED_PRECISION recipe); the options "
            "apply to the qwen3_5_27b_fp8__sm_120__tp4 target only"
        )
    raise NoTarget(
        f"compute capability {compute_capability}, text shape {shape}, "
        f"{'the' if recipe else 'not the'} FP8/NVFP4 MIXED_PRECISION recipe, "
        f"{mapping.world_size} ranks, speculative decoding "
        f"{spec_config.spec_dec_mode.name if spec_config is not None else 'off'}; "
        "the qwen3_5 targets are Qwen3.8-27B-NVFP4 on sm120 tp1 without speculative decoding, "
        "and Qwen3.5/3.6-27B-FP8 on sm120 tp4 (qwen3_5_27b_fp8__sm_120__tp4)"
    )
