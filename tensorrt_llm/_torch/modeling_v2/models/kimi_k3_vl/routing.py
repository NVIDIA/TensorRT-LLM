# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a KimiK3ForConditionalGeneration config lands. Read this file and you know.

``route`` is one forward-reading decision: the facts that fix which code runs,
compared against the deployments the targets below were written for. When none
fits it raises ``NoTarget`` stating those facts. In ``auto`` the engine then
uses the built-in Kimi K3 implementation; in ``require`` it raises that error.

The checkpoint declares the vision-language wrapper, and the language model's
shape lives in its ``text_config``, so that is what this tree reads. The MXFP4
targets on sm100 are text-only: they load no vision tower and refuse image input.

This module and the family modules it reads (``drafter_config``,
``engine_settings``, ``environment``) import no target package: declining a
deployment loads no modeling code and no native library.

The NVFP4 checkpoint on sm107 (Rubin) has one target per disaggregated layout
(``_SM107_TARGETS``): the one-GPU DWDP context servers of every deployment, and
the generation servers over Helix CP8 (MoE EP8, or MoE TP2 x EP4), over
attention DP16, and the ultra-low-latency (ULL) one over Helix CP16 with the
routed experts split MoE TP16 (``helix16_moetp16ep1``: DSpark with 7 draft
tokens, at most 4 requests per step, ``_check_sm107_ull``). ``_sm107_target``
reads the layout from the mapping, the MoE backend and the context-parallel
config. ULL also requires a KV transceiver, declines an explicit non-generation
role, and runs without a guided decoding backend. The SM107 kernels launch with PDL as a
constant, so a deployment that turns PDL off (``TRTLLM_ENABLE_PDL`` other than ``1``, as the
workers see it) gets ``NoTarget`` rather than launches that ignore the switch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

from tensorrt_llm._torch import kimi_k3_cache_policy as _kimi_k3_cache_policy
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.modelopt_config import canonicalize_quant_algo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, require_checkpoint_router, routes
from . import drafter_config as _drafter_config
from . import engine_settings as _engine_settings
from . import environment as _environment

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

# The MXFP4 checkpoint's config shape; see the note in the sibling gpt_oss
# routing module for what shape-sniffing does and does not pin.
#
# (num_hidden_layers, hidden_size, num_experts, routed_expert_hidden_size), all
# read from ``text_config``. The NVFP4 requant of the same checkpoint has this
# shape too; the quantization in ``config.json`` tells the two apart, and
# ``_unmet_settings`` also checks the quantization the engine resolved.
_SHAPE = (93, 7168, 896, 3584)

# Values of TRTLLM_LOW_M_GEMM_BACKEND that its parser reads as off, after it
# strips the value, lowercases it and maps "_" to "-".
_LOW_M_GEMM_OFF = frozenset({"", "0", "none", "off", "cublas", "cublaslt"})

# Values of ENABLE_PERFECT_ROUTER that turn the perfect router on; every other
# value leaves it off.
_PERFECT_ROUTER_ON = frozenset({"1", "expert_ids"})


def _low_m_gemm_off(value: Optional[str]) -> bool:
    return value is None or value.strip().lower().replace("_", "-") in _LOW_M_GEMM_OFF


def _perfect_router_off(value: Optional[str]) -> bool:
    return value not in _PERFECT_ROUTER_ON


def _unset_or(*values: str) -> Callable[[Optional[str]], bool]:
    return lambda value: value is None or value in values


# Environment switches the built-in implementation reads and the targets do
# not: the name, whether a value (None: unset) leaves the built-in on the path
# the targets run, as the switch's owner reads it, and those values in words.
# The switches the targets read are in ``environment.py``.
_ENV_SWITCHES = (
    ("ENABLE_PERFECT_ROUTER", _perfect_router_off, "any value but 1 or expert_ids"),
    ("EXPERT_STATISTIC_ITER_RANGE", _unset_or(), "unset"),
    (
        "TRTLLM_LOW_M_GEMM_BACKEND",
        _low_m_gemm_off,
        "unset or one of " + ", ".join(sorted(v for v in _LOW_M_GEMM_OFF if v)),
    ),
    ("TLLM_KDA_ENABLE_OPT_PREFILL", _unset_or("1"), "unset or 1"),
    ("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", _unset_or("1"), "unset or 1"),
    ("FLA_CONV_BACKEND", _unset_or("triton"), "unset or triton"),
    ("KIMI_K3_FP8_WEIGHT_READ_MOE_MLP", _unset_or("0"), "unset or 0"),
)


def _field(config: Any, name: str) -> Any:
    """Read ``name`` off a sub-config that may be an object or a plain dict."""
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


def _quant_algo(pretrained_config: Any) -> Optional[QuantAlgo]:
    """The quantization the checkpoint's config declares, as the engine reads it.

    The MXFP4 checkpoint declares its quantization inside
    ``text_config.quantization_config`` (compressed-tensors,
    ``mxfp4-pack-quantized``); ``KimiK3Config`` surfaces it and the model
    config reads it as W4A16_MXFP4. A checkpoint without quantization reads as
    none; the experts of either would land in a loader that reads packed MXFP4
    tensors.
    """
    from tensorrt_llm._torch.model_config import ModelConfig

    declared = getattr(pretrained_config, "quantization_config", None)
    if declared is None:
        return None
    try:
        quant_config, _ = ModelConfig.load_hf_quant_config(declared, "TRTLLM")
    except ValueError:
        return None
    return quant_config.quant_algo


def _parallel(m: Mapping) -> Optional[str]:
    """Name the parallel topology, or None if no target implements it.

    Attention and the dense layers are sharded 16 ways. The routed experts are
    split either 4 ways by tensor and 4 ways by expert, or 16 ways by tensor
    with every expert on every rank. The expert split decides which expert
    weights each rank loads and into which shapes, so it selects a target
    rather than a runtime branch.

    The 16-way tensor split counts only when the configuration asks for it. A
    mapping with no expert split resolves to the same sizes, but the built-in
    Kimi K3 model reads that default as expert parallelism over the 16 ranks
    (`moe_tp_ep_user_specified`), and so does this tree: no target serves it.
    """
    if not (
        m.world_size == 16 and m.tp_size == 16 and m.pp_size == 1 and not m.enable_attention_dp
    ):
        return None
    if m.moe_tp_size == 4 and m.moe_ep_size == 4:
        return "tp16_moetp4ep4"
    if m.moe_tp_size == 16 and m.moe_ep_size == 1 and getattr(m, "moe_tp_ep_user_specified", False):
        return "tp16_moetp16ep1"
    return None


def _unmet_settings(
    model_config: ModelConfig,
    llm_args: TorchLlmArgs,
    parallel: str,
    compute_capability: Tuple[int, int],
) -> List[str]:
    """The settings the ``parallel`` target needs that this deployment does not have.

    The targets check the same settings when they are built or on their first
    step. Checking them here first lets ``auto`` fall back to the built-in
    implementation instead of failing after the target is chosen.
    """
    unmet = []

    spec_config = model_config.spec_config
    if spec_config is not None:
        mode = spec_config.spec_dec_mode
        if parallel == "tp16_moetp16ep1":
            unmet.append(
                f"speculative decoding {mode.name}: the tp16_moetp16ep1 target decodes without "
                "speculation"
            )
        elif not (mode.is_sa() or mode.is_dspark()):
            unmet.append(
                f"speculative decoding {mode.name}: the tp16_moetp4ep4 target supports SA and "
                "DSpark with a standalone drafter"
            )
        elif mode.is_dspark() and spec_config.draft_is_embedded_in_target:
            unmet.append(
                "speculative decoding DSPARK with the draft embedded in the target: the "
                "tp16_moetp4ep4 target supports DSpark with a standalone drafter"
            )
        elif mode.is_dspark():
            # The drafter checkpoint's config, read by the functions the target's drafters apply when they are
            # built.
            sm = compute_capability[0] * 10 + compute_capability[1]
            reason = _drafter_config.standalone_drafter_declines(model_config, spec_config, sm)
            if reason is not None:
                unmet.append(
                    f"speculative decoding DSPARK: the tp16_moetp4ep4 target does not build this drafter: {reason}"
                )

    # The settings each target's _check_construction checks too, through the same family function. The KV cache
    # quantization is read as the engine will apply kv_cache_config.dtype, which it has not done yet.
    unmet.extend(
        _engine_settings.declines(model_config, engine_kv_cache_quant_algo(model_config, llm_args))
    )

    if getattr(llm_args, "torch_compile_config", None) is not None:
        unmet.append("torch_compile_config set: torch.compile does not trace the targets")
    sparse_attention = model_config.sparse_attention_config
    if sparse_attention is not None:
        unmet.append(
            f"sparse_attention_config {getattr(sparse_attention, 'algorithm', sparse_attention)}: the targets' MLA "
            "layers run dense attention"
        )

    kv_cache_config = llm_args.kv_cache_config
    if kv_cache_config.tokens_per_block != _engine_settings.TOKENS_PER_BLOCK:
        unmet.append(
            f"kv_cache_config.tokens_per_block {kv_cache_config.tokens_per_block}: the targets "
            f"need {_engine_settings.TOKENS_PER_BLOCK}"
        )
    if kv_cache_config.use_kv_cache_manager_v2 is not True:
        unmet.append(
            f"kv_cache_config.use_kv_cache_manager_v2 {kv_cache_config.use_kv_cache_manager_v2}: "
            "the targets keep the KDA states in the V2 hybrid cache manager"
        )
    if kv_cache_config.mamba_ssm_cache_dtype not in ("auto", "float32"):
        unmet.append(
            f"kv_cache_config.mamba_ssm_cache_dtype {kv_cache_config.mamba_ssm_cache_dtype}: "
            "the targets' KDA kernels keep fp32 recurrent states"
        )
    if kv_cache_config.mamba_state_config.kda_2fp4_replay:
        unmet.append(
            "kv_cache_config.mamba_state_config.kda_2fp4_replay true: the targets' KDA kernels keep "
            "fp32 recurrent states, not packed 2FP4 checkpoints"
        )

    moe_backend = str(model_config.moe_backend).upper()
    if moe_backend not in _engine_settings.MOE_BACKENDS:
        unmet.append(
            f"moe_config.backend {moe_backend}: the targets' routed experts run on "
            f"{', '.join(sorted(_engine_settings.MOE_BACKENDS))}"
        )
    if model_config.moe_load_balancer is not None:
        unmet.append("moe_config.load_balancer set: the targets do not support EPLB")
    if getattr(llm_args, "enable_return_routed_experts", False):
        unmet.append(
            "enable_return_routed_experts true: the targets' MoE does not record routed experts"
        )
    for name in ("use_cute_dsl_bf16_gemm", "use_cute_dsl_bf16_bmm"):
        if getattr(llm_args, name, False):
            unmet.append(f"{name} true: the targets run their bf16 projections on cuBLAS")

    for name, built_for, accepted in _ENV_SWITCHES:
        value = os.environ.get(name)
        if not built_for(value):
            unmet.append(
                f"environment {name}={value}: the targets do not read this switch and need it {accepted}"
            )
    for reason in _environment.declines():
        unmet.append(f"environment: {reason}")

    return unmet


# ---------------------------------------------------------------------------
# Kimi K3 NVFP4 on Rubin (sm107).
# ---------------------------------------------------------------------------

_SM107 = (10, 7)

# (layers, hidden, routed experts, experts per token, attention heads, q_lora_rank,
# kv_lora_rank, vocab), read from ``text_config``.
_SM107_SHAPE = (93, 7168, 896, 16, 96, 1536, 512, 163840)
_SM107_SHAPE_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "num_experts",
    "num_experts_per_token",
    "num_attention_heads",
    "q_lora_rank",
    "kv_lora_rank",
    "vocab_size",
)


# Generation steps of the ULL target: DSpark verifies 1 + 7 tokens per request, at most 4 requests.
_ULL_DRAFT_LEN = 7
_ULL_MAX_BATCH = 4
# MLA layers served with an FP8 KV cache under the NVFP4 KV cache (must match the engine policy).
_ULL_FP8_KV_LAYERS = frozenset({91, 92})
_FP8_KV_LAYERS_ENV = _kimi_k3_cache_policy.KIMI_K3_FP8_KV_LAYERS_ENV
_DEPRECATED_BF16_KV_LAYERS_ENV = "TLLM_KIMI_K3_BF16_KV_LAYERS"

# Target directory -> the layout it serves (for the NoTarget message).
_SM107_TARGETS = {
    "kimi_k3_nvfp4__sm_107__tp1": (
        "context servers: one rank (world 1), DWDP, moe_config.backend CUTEDSL"
    ),
    "kimi_k3_nvfp4__sm_107__helix8_moeep8": (
        "generation over Helix CP8 (tp 1, no attention DP, NCCL off for the all-to-all), "
        "MoE EP8, moe_config.backend CUTEDSL_FC12"
    ),
    "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4": (
        "generation over Helix CP8 (tp 1, no attention DP, NCCL off for the all-to-all), "
        "MoE TP2 x EP4, moe_config.backend CUTEDSL_FC12"
    ),
    "kimi_k3_nvfp4__sm_107__dep16": (
        "generation with attention DP over 16 ranks (tp 16), MoE EP16, "
        "moe_config.backend MEGAMOE_CUTEDSL"
    ),
    "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1": (
        "ultra-low-latency generation over Helix CP16 (tp 1, no attention DP, NCCL off and "
        f"fifo v2 for the all-to-all), MoE TP16, DSpark {_ULL_DRAFT_LEN}, at most "
        f"{_ULL_MAX_BATCH} requests"
    ),
}


def _sm107_target(mapping, llm_args) -> Optional[str]:
    """The SM107 target directory serving this layout, or None."""
    backend = llm_args.moe_config.backend
    moe = (mapping.moe_tp_size, mapping.moe_ep_size)
    helix = mapping.cp_size > 1 and mapping.has_cp_helix()
    if mapping.pp_size != 1:
        return None
    if (
        mapping.world_size == 1
        and mapping.cp_size == 1
        and moe == (1, 1)
        and backend == "CUTEDSL"
        and getattr(llm_args, "dwdp_config", None) is not None
    ):
        return "kimi_k3_nvfp4__sm_107__tp1"
    if (
        helix
        and mapping.cp_size == 8
        and mapping.tp_size == 1
        and not mapping.enable_attention_dp
        and backend == "CUTEDSL_FC12"
        and mapping.cp_config.get("use_nccl_for_alltoall") is False
    ):
        if moe == (1, 8):
            return "kimi_k3_nvfp4__sm_107__helix8_moeep8"
        if moe == (2, 4):
            return "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4"
    if (
        helix
        and mapping.cp_size == 16
        and mapping.tp_size == 1
        and not mapping.enable_attention_dp
        and moe == (16, 1)
        and mapping.cp_config.get("use_nccl_for_alltoall") is False
        and mapping.cp_config.get("fifo_version", 2) == 2
    ):
        return "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1"
    if (
        mapping.enable_attention_dp
        and mapping.world_size == 16
        and mapping.tp_size == 16
        and mapping.cp_size == 1
        and moe == (1, 16)
        and backend == "MEGAMOE_CUTEDSL"
    ):
        return "kimi_k3_nvfp4__sm_107__dep16"
    return None


def _worker_env(llm_args: TorchLlmArgs, name: str) -> Optional[str]:
    """``name`` as the workers see it: ``llm_args.env_overrides`` (applied on every rank, MPI
    ranks spawned before it was set included), else this process's environment."""
    overrides = getattr(llm_args, "env_overrides", None) or {}
    if name in overrides:
        return str(overrides[name])
    return os.environ.get(name)


def _mla_layer_ids(pretrained_config: Any) -> Optional[set[int]]:
    text = getattr(pretrained_config, "text_config", None) or pretrained_config
    linear_attn = getattr(text, "linear_attn_config", None)
    if linear_attn is None:
        return None
    num_layers = int(text.num_hidden_layers)
    return {
        int(layer_number) - 1
        for layer_number in linear_attn.get("full_attn_layers", ())
        if 0 < int(layer_number) <= num_layers
    }


def _check_ull_fp8_kv_layers(
    pretrained_config: Any, llm_args: TorchLlmArgs, mapping: Mapping
) -> None:
    """Raise ``NoTarget`` unless the worker's FP8 KV layer set matches ``_ULL_FP8_KV_LAYERS``."""
    raw = _worker_env(llm_args, _FP8_KV_LAYERS_ENV)
    if raw is None:
        raw = _worker_env(llm_args, _DEPRECATED_BF16_KV_LAYERS_ENV)
    mla_layers = _mla_layer_ids(pretrained_config)
    if raw is None:
        if mla_layers is not None and _kimi_k3_cache_policy.is_kimi_k3(pretrained_config):
            resolved = _kimi_k3_cache_policy.get_kimi_k3_fp8_kv_layer_ids(
                pretrained_config, nvfp4_enabled=True, mapping=mapping
            )
        else:
            resolved = _ULL_FP8_KV_LAYERS
    else:
        stripped = raw.strip()
        if not stripped:
            resolved = frozenset()
        else:
            parts = stripped.split(",")
            if any(not part.strip() for part in parts):
                raise NoTarget(
                    f"the sm107 Kimi K3 ULL target requires {_FP8_KV_LAYERS_ENV} to resolve to "
                    f"{sorted(_ULL_FP8_KV_LAYERS)}, got {raw!r}"
                )
            try:
                resolved = frozenset(int(part.strip()) for part in parts)
            except ValueError as exc:
                raise NoTarget(
                    f"the sm107 Kimi K3 ULL target requires {_FP8_KV_LAYERS_ENV} to resolve to "
                    f"{sorted(_ULL_FP8_KV_LAYERS)}, got {raw!r}"
                ) from exc
            if mla_layers is not None and not resolved <= mla_layers:
                raise NoTarget(
                    f"the sm107 Kimi K3 ULL target requires {_FP8_KV_LAYERS_ENV} to select MLA "
                    f"layers {sorted(_ULL_FP8_KV_LAYERS)}, got {sorted(resolved)}"
                )
    if resolved != _ULL_FP8_KV_LAYERS:
        raise NoTarget(
            "the sm107 Kimi K3 ULL target serves FP8 KV cache on MLA layers "
            f"{sorted(_ULL_FP8_KV_LAYERS)} ({_FP8_KV_LAYERS_ENV}), got {sorted(resolved)}"
        )


_ULL_MLA_LAYERS = (*range(3, 91, 4), 91, 92)
_ULL_ATTN_RES_BLOCK_SIZE = 12


def _is_fp8_block_scales(algo: Any) -> bool:
    if algo == QuantAlgo.FP8_BLOCK_SCALES:
        return True
    if isinstance(algo, str):
        return canonicalize_quant_algo(algo) == QuantAlgo.FP8_BLOCK_SCALES
    return False


def _check_ull_fp8_o_projections(model_config: ModelConfig) -> None:
    """Decline checkpoints whose layer-0 KDA or MLA ``o_proj`` is not 128x128 FP8 block-scaled."""
    mla_layers = _mla_layer_ids(model_config.pretrained_config)
    required_layers = (0, *(sorted(mla_layers) if mla_layers is not None else _ULL_MLA_LAYERS))

    default_qc = getattr(model_config, "quant_config", None)
    is_excluded = getattr(default_qc, "is_module_excluded_from_quantization", None)
    if callable(is_excluded):
        for layer_idx in required_layers:
            candidates = (
                f"language_model.model.layers.{layer_idx}.self_attn.o_proj",
                f"model.layers.{layer_idx}.self_attn.o_proj",
                f"layers.{layer_idx}.self_attn.o_proj",
            )
            if any(is_excluded(name) for name in candidates):
                raise NoTarget(
                    "the sm107 Kimi K3 ULL target requires FP8 block-scaled layer-0 and MLA "
                    f"o_proj, but layer {layer_idx} o_proj is excluded from quantization"
                )

    quant_dict = getattr(model_config, "quant_config_dict", None)
    default_algo = getattr(default_qc, "quant_algo", None)
    is_mixed = default_algo == QuantAlgo.MIXED_PRECISION
    if (isinstance(quant_dict, dict) and quant_dict) or is_mixed:
        resolved_dict = quant_dict if isinstance(quant_dict, dict) else {}
        has_attn_entries = any(".self_attn." in k for k in resolved_dict)
        missing_layers = []
        for layer_idx in required_layers:
            candidates = (
                f"language_model.model.layers.{layer_idx}.self_attn.o_proj",
                f"model.layers.{layer_idx}.self_attn.o_proj",
                f"layers.{layer_idx}.self_attn.o_proj",
            )
            matches = [resolved_dict[k] for k in candidates if k in resolved_dict]
            if matches:
                selected = matches[0]
                sel_algo = getattr(selected, "quant_algo", None)
                sel_group = getattr(selected, "group_size", None)
                if any(
                    not _is_fp8_block_scales(getattr(m, "quant_algo", None)) for m in matches
                ) or sel_group not in (None, 128):
                    raise NoTarget(
                        "the sm107 Kimi K3 ULL target requires 128x128 FP8 block-scaled "
                        f"layer-0 and MLA o_proj, got layer {layer_idx} o_proj "
                        f"quant_algo={sel_algo!r} group_size={sel_group!r}"
                    )
            else:
                missing_layers.append(layer_idx)
        if missing_layers and (
            is_mixed or (has_attn_entries and not _is_fp8_block_scales(default_algo))
        ):
            raise NoTarget(
                "the sm107 Kimi K3 ULL target requires FP8 block-scaled layer-0 and MLA o_proj, "
                f"but layer {missing_layers[0]} o_proj is absent from quant_config_dict"
            )
        return

    quant = getattr(model_config.pretrained_config, "quantization_config", None) or {}
    qlayers = quant.get("quantized_layers") or {}
    if isinstance(qlayers, dict) and qlayers:
        has_attn_entries = any(".self_attn." in k for k in qlayers)
        missing_layers = []
        for layer_idx in required_layers:
            candidates = (
                f"language_model.model.layers.{layer_idx}.self_attn.o_proj",
                f"model.layers.{layer_idx}.self_attn.o_proj",
                f"layers.{layer_idx}.self_attn.o_proj",
            )
            entries = [qlayers[k] for k in candidates if k in qlayers]
            if entries:
                selected = entries[0]
                sel_algo = selected.get("quant_algo") if isinstance(selected, dict) else None
                sel_group = selected.get("group_size") if isinstance(selected, dict) else None
                if any(
                    not _is_fp8_block_scales(e.get("quant_algo") if isinstance(e, dict) else None)
                    for e in entries
                ) or sel_group not in (None, 128):
                    raise NoTarget(
                        "the sm107 Kimi K3 ULL target requires 128x128 FP8 block-scaled "
                        f"layer-0 and MLA o_proj, got layer {layer_idx} o_proj "
                        f"quant_algo={sel_algo!r} group_size={sel_group!r}"
                    )
            else:
                missing_layers.append(layer_idx)
        if missing_layers and has_attn_entries:
            raise NoTarget(
                "the sm107 Kimi K3 ULL target requires FP8 block-scaled layer-0 and MLA o_proj, "
                f"but layer {missing_layers[0]} o_proj is absent from quantized_layers"
            )


def _check_ull_markov_head(markov_rank: Any, markov_head_type: Any) -> None:
    try:
        rank_int = int(markov_rank) if markov_rank is not None else 0
    except (TypeError, ValueError) as exc:
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires a DSpark Markov head "
            f"(markov_rank={markov_rank!r})"
        ) from exc
    if rank_int <= 0 or rank_int > 256 or rank_int % 16 != 0:
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires a DSpark Markov head with "
            f"markov_rank in 16..256 divisible by 16, got markov_rank={markov_rank!r}"
        )
    head_type = str(markov_head_type).lower() if markov_head_type is not None else None
    if head_type not in (None, "", "vanilla"):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target supports only vanilla DSpark Markov head, got "
            f"markov_head_type={head_type!r}"
        )


def _check_ull_drafter_checkpoint(spec: Any) -> None:
    """Validate DSpark drafter overrides and, when readable locally, its MLA + Markov config."""
    spec_rank = getattr(spec, "markov_rank", None)
    spec_head = getattr(spec, "markov_head_type", None)
    if spec_rank is not None:
        _check_ull_markov_head(spec_rank, spec_head)
    elif spec_head is not None and str(spec_head).lower() not in ("", "vanilla"):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target supports only vanilla DSpark Markov head, got "
            f"markov_head_type={str(spec_head).lower()!r}"
        )

    spec_model = getattr(spec, "speculative_model", None)
    if not isinstance(spec_model, (str, os.PathLike)):
        return
    cfg_path = Path(spec_model) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(cfg_data, dict):
        return
    if not (cfg_data.get("kv_lora_rank") and cfg_data.get("qk_rope_head_dim")):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires an MLA DSpark drafter "
            "(kv_lora_rank and qk_rope_head_dim required)"
        )
    dspark_cfg = cfg_data.get("dspark_config") or {}
    dflash_cfg = cfg_data.get("dflash_config") or {}
    markov_rank = None
    for candidate in (
        dspark_cfg.get("markov_rank") if isinstance(dspark_cfg, dict) else None,
        dflash_cfg.get("markov_rank") if isinstance(dflash_cfg, dict) else None,
        cfg_data.get("dspark_markov_rank"),
        cfg_data.get("markov_rank"),
    ):
        if candidate is not None:
            markov_rank = candidate
            break
    markov_head_type = None
    for candidate in (
        dspark_cfg.get("markov_head_type") if isinstance(dspark_cfg, dict) else None,
        dflash_cfg.get("markov_head_type") if isinstance(dflash_cfg, dict) else None,
        cfg_data.get("dspark_markov_head_type"),
        cfg_data.get("markov_head_type"),
    ):
        if candidate is not None:
            markov_head_type = candidate
            break
    _check_ull_markov_head(markov_rank, markov_head_type)


def _check_sm107_ull(model_config: ModelConfig, llm_args: TorchLlmArgs, mapping: Mapping) -> None:
    """Raise ``NoTarget`` unless the Helix CP16 / MoE TP16 deployment is the ULL generation server.

    The ULL target runs every KDA + MoE layer and every MoE of an MLA layer on fixed decode
    kernels compiled for 1 + 7 verified tokens per request and at most 32 rows per step.
    """
    transceiver = llm_args.cache_transceiver_config
    role = (_worker_env(llm_args, "TRTLLM_DISAGG_ROLE") or "").strip().lower()
    if transceiver is None or transceiver.backend is None:
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires a disaggregated generation server "
            "with cache_transceiver_config.backend"
        )
    if role and not role.startswith("gen"):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires a disaggregated generation server "
            f"with a KV cache transceiver, got role {role!r}"
        )
    if getattr(llm_args, "orchestrator_type", None) == "ray":
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires the MPI orchestrator "
            "(orchestrator_type='ray' is unsupported)"
        )
    prefill_cg = getattr(llm_args, "prefill_cuda_graph_backend", None)
    if prefill_cg is not None and str(prefill_cg).lower() != "disabled":
        raise NoTarget(
            "the sm107 Kimi K3 ULL target is generation-only and does not support "
            f"prefill_cuda_graph_backend={prefill_cg!r}"
        )
    layer_override_raw = _worker_env(llm_args, "TLLM_OVERRIDE_LAYER_NUM")
    if layer_override_raw is not None:
        try:
            layer_override = int(layer_override_raw)
        except ValueError as exc:
            raise NoTarget(
                f"the sm107 Kimi K3 ULL target requires {_SM107_SHAPE[0]} layers, "
                f"got invalid TLLM_OVERRIDE_LAYER_NUM={layer_override_raw!r}"
            ) from exc
        if layer_override > 0 and layer_override != _SM107_SHAPE[0]:
            raise NoTarget(
                f"the sm107 Kimi K3 ULL target requires {_SM107_SHAPE[0]} layers, "
                f"got TLLM_OVERRIDE_LAYER_NUM={layer_override_raw!r}"
            )
    fused_v = (
        (_worker_env(llm_args, "TRTLLM_FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE") or "").strip().lower()
    )
    if fused_v in ("1", "true", "yes", "on"):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires the packed-V cache pool "
            "(TRTLLM_FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE must be off)"
        )
    shared_draft_kv = _worker_env(llm_args, "TRTLLM_DISAGG_SHARED_DRAFT_KV")
    if shared_draft_kv not in ("1", "auto"):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires a unified draft KV cache "
            "(TRTLLM_DISAGG_SHARED_DRAFT_KV='1' or 'auto'), "
            f"got TRTLLM_DISAGG_SHARED_DRAFT_KV={shared_draft_kv!r}"
        )
    _check_ull_fp8_kv_layers(model_config.pretrained_config, llm_args, mapping)
    for flag in (
        "use_cute_dsl_bf16_bmm",
        "use_cute_dsl_bf16_gemm",
        "use_cute_dsl_blockscaling_bmm",
    ):
        if getattr(llm_args, flag, False) or getattr(model_config, flag, False):
            raise NoTarget(f"the sm107 Kimi K3 ULL target does not support {flag}")
    text_cfg = getattr(model_config.pretrained_config, "text_config", None)
    if hasattr(model_config.pretrained_config, "llama_4_scaling") or (
        text_cfg is not None and hasattr(text_cfg, "llama_4_scaling")
    ):
        raise NoTarget("the sm107 Kimi K3 ULL target does not support llama_4_scaling")
    if text_cfg is not None and not getattr(text_cfg, "mla_use_output_gate", True):
        raise NoTarget("the sm107 Kimi K3 ULL target requires mla_use_output_gate=True")
    if (
        text_cfg is not None
        and getattr(text_cfg, "attn_res_block_size", _ULL_ATTN_RES_BLOCK_SIZE)
        != _ULL_ATTN_RES_BLOCK_SIZE
    ):
        raise NoTarget(
            f"the sm107 Kimi K3 ULL target requires attn_res_block_size={_ULL_ATTN_RES_BLOCK_SIZE}, "
            f"got {getattr(text_cfg, 'attn_res_block_size', None)!r}"
        )
    _check_ull_fp8_o_projections(model_config)
    if getattr(llm_args, "disable_overlap_scheduler", False):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires the overlap scheduler "
            "(disable_overlap_scheduler=False)"
        )
    if hasattr(llm_args, "cuda_graph_config") and llm_args.cuda_graph_config is None:
        raise NoTarget("the sm107 Kimi K3 ULL target requires CUDA graphs (cuda_graph_config)")
    if llm_args.guided_decoding_backend is not None:
        raise NoTarget("the sm107 Kimi K3 ULL target does not support guided_decoding_backend")
    if not mapping.moe_tp_ep_user_specified:
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires explicit MoE TP16 "
            "(set moe_tensor_parallel_size=16)"
        )
    if llm_args.moe_config.backend != "CUTEDSL_FC12":
        raise NoTarget("the sm107 Kimi K3 ULL target requires moe_config.backend CUTEDSL_FC12")
    from tensorrt_llm.functional import AllReduceStrategy

    if hasattr(llm_args, "allreduce_strategy") and llm_args.allreduce_strategy not in (
        "AUTO",
        "MNNVL",
    ):
        raise NoTarget("the sm107 Kimi K3 ULL target requires allreduce_strategy AUTO or MNNVL")
    if hasattr(model_config, "allreduce_strategy") and model_config.allreduce_strategy not in (
        AllReduceStrategy.AUTO,
        AllReduceStrategy.MNNVL,
    ):
        raise NoTarget("the sm107 Kimi K3 ULL target requires allreduce_strategy AUTO or MNNVL")
    preemption = getattr(getattr(llm_args, "scheduler_config", None), "gen_preemption", None)
    if getattr(preemption, "enabled", False):
        raise NoTarget("the sm107 Kimi K3 ULL target does not support GEN slot preemption")
    if getattr(llm_args.kv_cache_config, "enable_kv_pool_rebalance", False):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires kv_cache_config.enable_kv_pool_rebalance=False"
        )

    spec = llm_args.speculative_config
    if getattr(spec, "draft_is_embedded_in_target", False):
        raise NoTarget("the sm107 Kimi K3 ULL target requires a standalone MLA DSpark drafter")
    draft_backend = getattr(spec, "attention_backend", None)
    if draft_backend is not None and str(draft_backend).upper() not in ("AUTO", "CUTEDSL"):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires a CUTEDSL MLA DSpark drafter, got "
            f"attention_backend={draft_backend!r}"
        )
    _check_ull_drafter_checkpoint(spec)
    draft_len = getattr(spec, "max_draft_len", None)
    if draft_len != _ULL_DRAFT_LEN:
        raise NoTarget(
            f"the sm107 Kimi K3 ULL target verifies 1 + {_ULL_DRAFT_LEN} tokens, got max_draft_len "
            f"{draft_len}"
        )
    if getattr(spec, "enable_confidence_scheduling", False):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires fixed-length DSpark; "
            "enable_confidence_scheduling is unsupported"
        )
    for field in (
        "acceptance_rate_window_size",
        "acceptance_rate_threshold",
        "max_concurrency",
        "draft_len_schedule",
    ):
        if getattr(spec, field, None) is not None:
            raise NoTarget(
                f"the sm107 Kimi K3 ULL target requires fixed-length DSpark; {field} is unsupported"
            )
    if not 1 <= (llm_args.max_batch_size or 0) <= _ULL_MAX_BATCH:
        raise NoTarget(
            f"the sm107 Kimi K3 ULL target serves 1..{_ULL_MAX_BATCH} requests per step, got "
            f"max_batch_size {llm_args.max_batch_size}"
        )
    from ..._router_index import _modeling_v2_set_explicitly

    if hasattr(llm_args, "model_fields_set") and not _modeling_v2_set_explicitly(llm_args):
        return
    if (
        getattr(model_config, "moe_tactic", None) is not None
        or getattr(getattr(model_config, "spec_config", None), "moe_tactic", None) is not None
    ):
        return

    import torch

    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

    explicitly_requested = (
        model_config.allreduce_strategy == AllReduceStrategy.MNNVL
        if hasattr(model_config, "allreduce_strategy")
        else getattr(llm_args, "allreduce_strategy", None) == "MNNVL"
    )
    ull_mapping = mapping.repurpose_helix_cp_to_tp().mapping_for_full_rows()
    if not MNNVLAllReduce.is_mnnvl(
        ull_mapping,
        torch.bfloat16,
        explicitly_requested=explicitly_requested,
        local_only=True,
    ):
        raise NoTarget(
            "the sm107 Kimi K3 ULL target requires MNNVL CUDA NVLink multicast for its "
            "layer-0 pushed TP16 all-reduce"
        )


def _rubin_helpers_available() -> bool:
    """Defer the CuTe DSL import until a target needs Rubin routed experts."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    return IS_CUTLASS_DSL_RUBIN_AVAILABLE


def _check_sm107(model_config: ModelConfig, llm_args: TorchLlmArgs) -> str:
    """Return the sm107 target directory, or raise ``NoTarget`` saying why none fits."""
    pretrained_config = model_config.pretrained_config
    text = getattr(pretrained_config, "text_config", None)
    if text is None:
        raise NoTarget("the sm107 Kimi K3 targets need the composite checkpoint's text_config")
    shape = tuple(getattr(text, name, None) for name in _SM107_SHAPE_FIELDS)
    if shape != _SM107_SHAPE:
        raise NoTarget(f"text_config shape {shape} is not Kimi K3's {_SM107_SHAPE}")
    quant = getattr(pretrained_config, "quantization_config", None) or {}
    experts = [
        value
        for name, value in (quant.get("quantized_layers", {}) or {}).items()
        if name.endswith(".experts")
    ]
    if not experts or any(value.get("quant_algo") != "NVFP4" for value in experts):
        raise NoTarget("the sm107 Kimi K3 targets need the NVFP4 checkpoint (NVFP4 routed experts)")
    spec_config = model_config.spec_config
    if spec_config is None or not spec_config.spec_dec_mode.is_dspark():
        raise NoTarget(
            "the sm107 Kimi K3 targets run DSpark speculative decoding, got "
            f"{spec_config.spec_dec_mode.name if spec_config is not None else 'none'}"
        )
    kv_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv_algo != QuantAlgo.NVFP4:
        raise NoTarget(f"the sm107 Kimi K3 targets run an NVFP4 KV cache, got {kv_algo}")
    pdl = _worker_env(llm_args, "TRTLLM_ENABLE_PDL")
    if pdl not in (None, "1"):
        raise NoTarget(
            f"the sm107 Kimi K3 targets launch their kernels with PDL, got TRTLLM_ENABLE_PDL={pdl!r}"
        )
    # These are also rejected by the target constructors. Check them here so
    # ``modeling_v2=auto`` can choose V1 instead of failing during model load.
    attn_backend = getattr(model_config, "attn_backend", "TRTLLM")
    if attn_backend.upper() != "TRTLLM":
        raise NoTarget(
            f"the sm107 Kimi K3 targets support only attn_backend='TRTLLM', got {attn_backend!r}"
        )
    if getattr(model_config, "sparse_attention_config", None) is not None:
        raise NoTarget("the sm107 Kimi K3 targets do not support sparse attention")
    if getattr(model_config, "moe_load_balancer", None) is not None:
        raise NoTarget("the sm107 Kimi K3 targets do not support EPLB or replicated expert slots")
    if getattr(model_config, "moe_disable_finalize_fusion", False):
        raise NoTarget(
            "the sm107 Kimi K3 targets require the fused-finalize kernels "
            "(moe_disable_finalize_fusion / FORCE_DETERMINISTIC is not supported)"
        )
    if getattr(llm_args, "enable_locality_domains", False):
        raise NoTarget("the sm107 Kimi K3 targets do not support locality domains")

    mapping = model_config.mapping
    backend = llm_args.moe_config.backend
    target = _sm107_target(mapping, llm_args)
    seen = (
        f"world_size={mapping.world_size} pp={mapping.pp_size} tp={mapping.tp_size} "
        f"cp={mapping.cp_size} helix={mapping.cp_size > 1 and mapping.has_cp_helix()} "
        f"attention_dp={mapping.enable_attention_dp} moe_tp={mapping.moe_tp_size} "
        f"moe_ep={mapping.moe_ep_size} moe_backend={backend} "
        f"cp_nccl_alltoall={mapping.cp_config.get('use_nccl_for_alltoall')} "
        f"cp_fifo_version={mapping.cp_config.get('fifo_version', 2)} "
        f"dwdp={getattr(llm_args, 'dwdp_config', None) is not None}"
    )
    if target is None:
        layouts = "; ".join(f"{name}: {layout}" for name, layout in _SM107_TARGETS.items())
        raise NoTarget(
            f"{seen}: no sm107 Kimi K3 target serves this layout. The targets: {layouts}"
        )
    if target in (
        "kimi_k3_nvfp4__sm_107__tp1",
        "kimi_k3_nvfp4__sm_107__helix8_moeep8",
        "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4",
    ):
        if not _rubin_helpers_available():
            raise NoTarget(f"{target}: {backend} on SM107 requires the Rubin CuTe DSL helpers")
        try:
            _engine_settings.cutedsl_nvfp4_inter_part(
                getattr(text, "routed_expert_hidden_size", None),
                getattr(text, "moe_intermediate_size", None),
                mapping.moe_tp_size,
                sm=107,
                fc12=backend == "CUTEDSL_FC12",
            )
        except ValueError as exc:
            raise NoTarget(f"{target}: {exc}") from exc
    if target == "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1":
        _check_sm107_ull(model_config, llm_args, mapping)
    if target == "kimi_k3_nvfp4__sm_107__dep16":
        require_checkpoint_router(llm_args)
    logger.info(
        f"modeling_v2 kimi_k3_vl: {target} rank={mapping.rank} {seen} kv={kv_algo} "
        f"spec={spec_config.spec_dec_mode.name}"
    )
    return target


@routes("KimiK3ForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    Each target is imported where it is returned, so declining imports no
    target package. With a standalone DSpark drafter, the tp16_moetp4ep4 check
    loads the drafter checkpoint's config.json through the family's
    ``drafter_config``.
    """
    if compute_capability == _SM107:
        target = _check_sm107(model_config, llm_args)
        if target == "kimi_k3_nvfp4__sm_107__tp1":
            from .kimi_k3_nvfp4__sm_107__tp1.modeling import ModelingV2KimiK3Nvfp4Sm107Tp1

            return ModelingV2KimiK3Nvfp4Sm107Tp1
        if target == "kimi_k3_nvfp4__sm_107__helix8_moeep8":
            from .kimi_k3_nvfp4__sm_107__helix8_moeep8.modeling import (
                ModelingV2KimiK3Nvfp4Sm107Helix8Moeep8,
            )

            return ModelingV2KimiK3Nvfp4Sm107Helix8Moeep8
        if target == "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4":
            from .kimi_k3_nvfp4__sm_107__helix8_moetp2ep4.modeling import (
                ModelingV2KimiK3Nvfp4Sm107Helix8Moetp2ep4,
            )

            return ModelingV2KimiK3Nvfp4Sm107Helix8Moetp2ep4
        if target == "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1":
            from .kimi_k3_nvfp4__sm_107__helix16_moetp16ep1.modeling import (
                ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1,
            )

            model_config.extra_attrs["kimi_k3_ull_pin_executor"] = _worker_env(
                llm_args, "TLLM_NUMA_AWARE_WORKER_AFFINITY"
            ) in (None, "1")
            return ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1
        from .kimi_k3_nvfp4__sm_107__dep16.modeling import ModelingV2KimiK3Nvfp4Sm107Dep16

        return ModelingV2KimiK3Nvfp4Sm107Dep16

    pretrained_config = model_config.pretrained_config
    mapping = model_config.mapping
    text_config = getattr(pretrained_config, "text_config", None)
    shape = (
        None
        if text_config is None
        else tuple(
            _field(text_config, name)
            for name in (
                "num_hidden_layers",
                "hidden_size",
                "num_experts",
                "routed_expert_hidden_size",
            )
        )
    )
    quant_algo = _quant_algo(pretrained_config)
    parallel = _parallel(mapping)
    mxfp4_on_sm100 = (
        compute_capability == _engine_settings.SM
        and shape == _SHAPE
        and quant_algo == QuantAlgo.W4A16_MXFP4
    )

    if mxfp4_on_sm100 and parallel is not None:
        unmet = _unmet_settings(model_config, llm_args, parallel, compute_capability)
        if unmet:
            raise NoTarget(f"the {parallel} target needs other settings: " + "; ".join(unmet))

    if mxfp4_on_sm100 and parallel == "tp16_moetp4ep4":
        from .kimi_k3_mxfp4__sm_100__tp16_moetp4ep4.modeling import (
            ModelingV2KimiK3Mxfp4Sm100Tp16Moetp4ep4,
        )

        return ModelingV2KimiK3Mxfp4Sm100Tp16Moetp4ep4

    if mxfp4_on_sm100 and parallel == "tp16_moetp16ep1":
        from .kimi_k3_mxfp4__sm_100__tp16_moetp16ep1.modeling import (
            ModelingV2KimiK3Mxfp4Sm100Tp16Moetp16ep1,
        )

        return ModelingV2KimiK3Mxfp4Sm100Tp16Moetp16ep1

    raise NoTarget(
        f"compute capability {compute_capability}, text_config shape {shape}, "
        f"quantization {quant_algo.name if quant_algo is not None else 'none'}, parallel "
        f"ws={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} "
        f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size} "
        f"split_set={getattr(mapping, 'moe_tp_ep_user_specified', False)} "
        f"attention_dp={mapping.enable_attention_dp}; the kimi_k3_vl targets are the MXFP4 "
        "Kimi K3 checkpoint on sm100 (GB200 or B200), 16 ranks of tensor-parallel attention, with the "
        "experts split moe_tp 4 x moe_ep 4 or, set explicitly, moe_tp 16 x moe_ep 1"
    )
