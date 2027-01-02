# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# --------------------------------------------------
# Portions of this code were derived from DeepSeek‑V3:
#   https://github.com/deepseek-ai/DeepSeek-V3
#
# MIT License

# Copyright (c) 2023 DeepSeek

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# --------------------------------------------------

import copy
import inspect
import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Union

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig, TorchLlmArgs

import torch
import triton
import triton.language as tl
from torch import nn
from tqdm import tqdm
from transformers import PretrainedConfig

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._ipc_utils import can_access_peer
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f, is_sm_120f
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp8_block_scales import k32_shared_piece, pack_k32_scales

from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttentionMetadata
from ..attention.mla import MLA
from ..custom_ops import router_logit_partials as router_partials
from ..custom_ops.router_logit_partials import RouterLogitPartials
from ..custom_ops.torch_custom_ops import router_gemm_autotuned
from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from ..distributed import (
    AllReduce,
    AllReduceFusionOp,
    AllReduceParams,
    MoEAllReduce,
    MoEAllReduceParams,
    allgather,
)
from ..mmap_utils import pageout_file_backed_regions
from ..model_config import ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.engram import Engram, EngramConfig, EngramHashProvider
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import (
    FP8BlockScalesK32LinearMethod,
    Linear,
    TensorParallelMode,
    WeightsLoadingConfig,
)
from ..modules.mhc.hyper_connection import HCHead, HCState, mHC
from ..modules.multi_stream_utils import (
    do_multi_stream,
    forks_now,
    maybe_execute_in_parallel,
    maybe_execute_in_parallel_and_combine,
)
from ..modules.rms_norm import RMSNorm
from ..moe.fused_moe import (
    DEFAULT_MOE_ACTIVATION,
    DeepSeekV4MoeRoutingMethod,
    MoE,
    MoEWeightLoadingMode,
    SwigluActivation,
    VanillaMoE,
    create_moe,
    is_moe_weight_owner,
)
from ..moe.fused_moe.mega_moe import MegaMoECuteDsl
from ..moe.fused_moe.moe_scheduler import FusedCommMoEScheduler, MoEForwardHooks
from ..peft.lora.layer import LoraLayer
from ..pyexecutor.runtime_hooks import OverlapPrefetch, RuntimeHooks
from ..speculative import SpecMetadata, get_num_extra_kv_tokens
from ..utils import (
    AuxStreamType,
    EventType,
    Fp4QuantizedTensor,
    create_lm_head_tp_mapping,
    decode_stream_priority,
    replace_parameter_and_save_metadata,
)
from .modeling_speculative import SpecDecOneEngineForCausalLM
from .modeling_utils import (
    DecoderModel,
    EagerFusionConfig,
    filter_weights,
    layerwise_moe_quant_config,
    register_auto_model,
)


@triton.jit
def weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """
    Dequantizes weights using the provided scaling factors and stores the result.

    Args:
        x_ptr (tl.pointer): Pointer to the quantized weights.
        s_ptr (tl.pointer): Pointer to the scaling factors.
        y_ptr (tl.pointer): Pointer to the output buffer for dequantized weights.
        M (int): Number of rows in the weight matrix.
        N (int): Number of columns in the weight matrix.
        BLOCK_SIZE (tl.constexpr): Size of the block for tiling.

    Returns:
        None
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    n = tl.cdiv(N, BLOCK_SIZE)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    s = tl.load(s_ptr + pid_m * n + pid_n)
    y = x * s
    tl.store(y_ptr + offs, y, mask=mask)


def weight_dequant(x: torch.Tensor, s: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """
    Dequantizes the given weight tensor using the provided scale tensor.

    Args:
        x (torch.Tensor): The quantized weight tensor of shape (M, N).
        s (torch.Tensor): The scale tensor of shape (M, N).
        block_size (int, optional): The block size to use for dequantization. Defaults to 128.

    Returns:
        torch.Tensor: The dequantized weight tensor of the same shape as `x`.

    Raises:
        AssertionError: If `x` or `s` are not contiguous or if their dimensions are not 2.
    """
    assert x.is_contiguous() and s.is_contiguous(), "Input tensors must be contiguous"
    assert x.dim() == 2 and s.dim() == 2, "Input tensors must have 2 dimensions"
    if s.dtype != torch.float32:
        s = s.float()
    M, N = x.size()
    y = torch.empty_like(x, dtype=torch.get_default_dtype())
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE"]), triton.cdiv(N, meta["BLOCK_SIZE"]))  # noqa: E731
    weight_dequant_kernel[grid](x, s, y, M, N, BLOCK_SIZE=block_size)
    return y


def _deepseek_v4_layer_compress_ratio(
    config: PretrainedConfig,
    model_config: ModelConfig,
    layer_idx: Optional[int],
) -> int:
    """This layer's KV compression ratio, or 0 when the config declares none.

    The sparse-attention config wins over the pretrained config, and layers past
    the end of the list clamp to the last entry (matching the reference, which
    indexes MTP layers off the tail).
    """
    compress_ratios = None
    if model_config.sparse_attention_config is not None:
        compress_ratios = getattr(model_config.sparse_attention_config, "compress_ratios", None)
    if not compress_ratios:
        compress_ratios = getattr(config, "compress_ratios", None)

    if compress_ratios and layer_idx is not None:
        return compress_ratios[min(layer_idx, len(compress_ratios) - 1)]
    return 0


def _deepseek_v4_pos_embd_params(
    config: PretrainedConfig,
    model_config: ModelConfig,
    layer_idx: Optional[int],
    predicted_tokens_per_seq: int = 1,
    *,
    long_range: Optional[bool] = None,
) -> PositionalEmbeddingParams:
    """RoPE parameters for one layer.

    ``long_range`` selects between the YaRN + ``compress_rope_theta`` branch and
    the base-RoPE branch. Leave it ``None`` for the V4 rule (``ratio > 1``);
    DeepSeek-V4.1 passes ``ratio != 0`` because its ratio-1 layers are indexed
    long-range layers that merely skip KV pooling (see
    ``_deepseek_v41_pos_embd_params``).
    """
    # Match the spec/overlap headroom that py_executor_creator applies
    # to model_engine_max_seq_len before sizing the KV cache. The overlap
    # branch is included unconditionally because disable_overlap_scheduler
    # isn't reachable here; the overshoot when overlap is actually off is
    # at most predicted_tokens_per_seq positions (= 1 + max_total_draft_tokens,
    # which can exceed max_draft_len for tree-shaped drafts).
    runtime_max_seq_len = model_config.max_seq_len
    if runtime_max_seq_len is not None and model_config.spec_config is not None:
        runtime_max_seq_len += 2 * max(0, predicted_tokens_per_seq - 1)
        runtime_max_seq_len += get_num_extra_kv_tokens(model_config.spec_config)
    rope_params = RopeParams.from_config(config)
    if runtime_max_seq_len is not None:
        rope_params.max_seq_len = runtime_max_seq_len

    compress_ratio = _deepseek_v4_layer_compress_ratio(config, model_config, layer_idx)
    if long_range is None:
        long_range = compress_ratio > 1

    if long_range:
        rope_params.theta = getattr(config, "compress_rope_theta", rope_params.theta)
        rope_params.scale_type = RotaryScalingType.yarn
        # DeepSeek-V4 reference applies YaRN frequency interpolation but does
        # not scale the cos/sin amplitudes.
        rope_params.mscale = 0.0
        rope_params.mscale_all_dim = 0.0
        pos_type = PositionEmbeddingType.yarn
    else:
        # DeepSeek-V4 reference uses base RoPE, without YaRN, for SWA-only
        # layers. Internal configs normalize checkpoint ratio 0 to 1, so both
        # values are treated as uncompressed here.
        rope_params.theta = getattr(config, "rope_theta", rope_params.theta)
        rope_params.scale_type = RotaryScalingType.none
        rope_params.scale = 1.0
        pos_type = PositionEmbeddingType.rope_gptj

    return PositionalEmbeddingParams(
        type=pos_type,
        rope=rope_params,
        is_neox=False,
    )


@torch.compile(dynamic=True)
def moe_reduce_add_shared_output(routed_output, shared_output):
    routed_output = torch.sum(routed_output, dim=1, keepdim=False)
    return shared_output + routed_output


# Per-attention parameter renames inside `attn.<X>` / `mtp.0.attn.<X>`.
# Maps checkpoint name component → model name component.
_ATTN_PARAM_RENAME = {
    "wq_a": "q_a_proj",
    "wq_b": "q_b_proj",
    "wkv": "kv_a_proj_with_mqa",
    "wo_b": "o_b_proj",
    "q_norm": "q_a_layernorm",
    "kv_norm": "kv_a_layernorm",
}

# Shared expert leaf rename: checkpoint w1/w3/w2 → model gate/up/down. The
# loader's `params_map` then fuses `gate_proj` + `up_proj` into `gate_up_proj`.
_SHARED_EXPERT_RENAME = {
    "w1": "gate_proj",
    "w3": "up_proj",
    "w2": "down_proj",
}


def _get_deepseek_v4_routed_moe_scale_name(weights: Dict, key_prefix: str) -> str:
    """Return the model scale suffix for routed-expert checkpoint tensors."""
    for key, value in weights.items():
        if (
            key.startswith(key_prefix)
            and ".ffn.experts." in key
            and key.endswith(".weight")
            and getattr(value, "ndim", 0) == 2
            and getattr(value, "dtype", None) in (torch.int8, torch.uint8)
        ):
            return "weight_scale"
    return "weight_scale_inv"


def _rename_deepseek_v4_attn_subkey(rest: str) -> str:
    """Rename a DeepSeek-V4 attention checkpoint subkey."""
    if rest == "attn_sink":
        return "attn_sink"
    if rest == "wo_a.weight":
        return "o_a_proj"
    if rest == "wo_a.scale":
        return "o_a_proj.weight_scale_inv"
    if rest.startswith("compressor.") or rest.startswith("indexer."):
        return rest.replace(".scale", ".weight_scale_inv")
    head, sep, tail = rest.partition(".")
    new_head = _ATTN_PARAM_RENAME.get(head, head)
    if tail == "scale":
        tail = "weight_scale_inv"
    return f"{new_head}.{tail}" if sep else new_head


def _rename_deepseek_v4_ffn_subkey(rest: str, routed_moe_scale_name: str) -> str:
    """Rename a DeepSeek-V4 FFN checkpoint subkey."""
    if rest == "gate.bias":
        return "gate.e_score_correction_bias"
    if rest == "gate.bias_vl":
        # V4.1 ships a second router bias used in place of `gate.bias` for image
        # tokens (`inference/model.py:816`). Present for every MoE layer in the
        # checkpoint whether or not the vision tower is enabled, so it is renamed
        # -- and loaded -- unconditionally; `DeepseekV4Gate` decides whether the
        # parameter exists.
        return "gate.e_score_correction_bias_vl"
    if rest.startswith("experts.") and rest.endswith(".scale"):
        return f"{rest[: -len('.scale')]}.{routed_moe_scale_name}"
    rest = rest.replace(".scale", ".weight_scale_inv")
    if rest.startswith("shared_experts."):
        parts = rest.split(".")
        if len(parts) >= 2 and parts[1] in _SHARED_EXPERT_RENAME:
            parts[1] = _SHARED_EXPERT_RENAME[parts[1]]
        rest = ".".join(parts)
    return rest


def _maybe_view_deepseek_v4_routed_moe_tensor(
    model_key: str, tensor: torch.Tensor, routed_moe_scale_name: str
) -> torch.Tensor:
    """Expose packed MXFP4 routed-expert tensors through their uint8 view."""
    if (
        routed_moe_scale_name == "weight_scale"
        and ".mlp.experts." in model_key
        and (model_key.endswith(".weight") or model_key.endswith(".weight_scale"))
        and tensor.dtype != torch.uint8
    ):
        return tensor.view(torch.uint8)
    return tensor


def _resolve_enable_fused_hc(config: PretrainedConfig) -> bool:
    """Resolve the DeepSeek-V4 fused HC boundary-fusion knob."""
    env = os.environ.get("TRTLLM_MHC_ENABLE_FUSED_HC")
    if env is not None:
        return env not in ("0", "false", "False")
    return bool(getattr(config, "enable_fused_hc", True))


def _normalize_deepseek_v4_nvfp4_mixed_precision_config(
    model_config: ModelConfig[PretrainedConfig],
) -> ModelConfig[PretrainedConfig]:
    """Resolve FP8 base layers in DeepSeek-V4 NVFP4 checkpoints."""
    quant_config = model_config.quant_config
    hf_quant_config = getattr(model_config.pretrained_config, "quantization_config", None)
    layer_quant_configs = model_config.quant_config_dict or {}
    has_nvfp4_experts = any(
        name.endswith(".mlp.experts") and config.quant_algo == QuantAlgo.NVFP4
        for name, config in layer_quant_configs.items()
    )
    if (
        quant_config.quant_algo != QuantAlgo.MIXED_PRECISION
        or not has_nvfp4_experts
        or not isinstance(hf_quant_config, dict)
        or hf_quant_config.get("quant_method") != "fp8"
        or tuple(hf_quant_config.get("weight_block_size", ())) != (128, 128)
    ):
        return model_config

    default_exclude = ["*kv_b_proj*", "*k_b_proj*", "*eh_proj*"]
    hf_exclude_modules = hf_quant_config.get("modules_to_not_convert") or []
    exclude_modules = list(dict.fromkeys(list(hf_exclude_modules) + default_exclude))
    fp8_quant_config = quant_config.model_copy(
        deep=True,
        update={
            "quant_algo": QuantAlgo.FP8_BLOCK_SCALES,
            "group_size": 128,
            "exclude_modules": exclude_modules,
        },
    )
    fp8_quant_config.__dict__.pop("quant_mode", None)
    fp8_quant_config.__dict__.pop("layer_quant_mode", None)
    model_config.quant_config = fp8_quant_config
    return model_config


def _copy_deepseek_v4_fused_a_weight_scale(
    module: Linear, fused_a: torch.Tensor, fused_a_scale: torch.Tensor
) -> None:
    if tuple(module.weight_scale.shape) == tuple(fused_a_scale.shape):
        module.weight_scale.data.copy_(fused_a_scale)
        return

    if (
        module.weight_scale.ndim == 2
        and fused_a_scale.ndim == 2
        and module.weight_scale.shape[0] >= fused_a_scale.shape[0]
        and module.weight_scale.shape[1] == fused_a_scale.shape[1]
    ):
        module.weight_scale.data[0 : fused_a_scale.shape[0]].copy_(fused_a_scale)
        return

    expected_fp8_scale_shape = (
        math.ceil(fused_a.shape[0] / 128),
        math.ceil(fused_a.shape[1] / 128),
    )
    can_rebuild_fp8_scale = (
        fused_a_scale.ndim == 2
        and tuple(fused_a_scale.shape) == expected_fp8_scale_shape
        and tuple(module.weight.shape) == tuple(fused_a.shape)
    )
    if not can_rebuild_fp8_scale:
        raise RuntimeError(
            "DeepSeek-V4 fused A projection weight_scale shape mismatch: "
            f"module={tuple(module.weight_scale.shape)}, checkpoint={tuple(fused_a_scale.shape)}, "
            f"weight={tuple(module.weight.shape)}, checkpoint_weight={tuple(fused_a.shape)}"
        )

    corrected_weight_scale = nn.Parameter(
        torch.empty(
            fused_a_scale.shape,
            dtype=module.weight_scale.dtype,
            device=module.weight_scale.device,
        ),
        requires_grad=False,
    )
    replace_parameter_and_save_metadata(
        module,
        "weight_scale",
        corrected_weight_scale,
        module.rebuild_tensor_metadata,
    )

    module.weight_scale.data.copy_(fused_a_scale)


_ROUTED_MOE_WEIGHT_SCALE_ALGOS = frozenset(
    algo
    for algo in (
        getattr(QuantAlgo, "W4A16_MXFP4", None),
        getattr(QuantAlgo, "W4A8_MXFP4_MXFP8", None),
        getattr(QuantAlgo, "W4A8_MXFP4_FP8", None),
        getattr(QuantAlgo, "NVFP4_PLUS", None),
        getattr(QuantAlgo, "NVFP4", None),
    )
    if algo is not None
)


def _routed_moe_scale_names_from_model_config(
    model_config: Any, num_hidden_layers: int, num_mtp_layers: int = 1
) -> Dict[int, str]:
    """Build per-layer routed-MoE scale suffixes from ``model_config``."""
    qdict = getattr(model_config, "quant_config_dict", None) or {}
    default_qc = getattr(model_config, "quant_config", None)
    result: Dict[int, str] = {}
    for layer_idx in range(num_hidden_layers + max(1, num_mtp_layers)):
        qc = qdict.get(f"model.layers.{layer_idx}.mlp.experts", default_qc)
        algo = getattr(qc, "quant_algo", None)
        if algo is not None:
            result[layer_idx] = (
                "weight_scale" if algo in _ROUTED_MOE_WEIGHT_SCALE_ALGOS else "weight_scale_inv"
            )
    return result


def _remap_deepseek_v4_checkpoint_keys(
    weights: Dict,
    num_hidden_layers: int,
    kv_lora_rank: int = 448,
    *,
    routed_moe_scale_names: Optional[Dict[int, str]] = None,
) -> Dict:
    """Convert DeepSeek-V4 checkpoint keys to model named-parameter keys.

    Why: the upstream DS-V4 release uses keys like ``layers.X.attn.wkv.weight``,
    ``mtp.0.ffn.experts.0.w1.scale``, ``embed.weight``, ``head.weight``. The
    TRT-LLM model exposes them as ``model.layers.X.self_attn.kv_a_proj_with_mqa.weight``,
    ``model.layers.{N}.mlp.experts.0.w1.weight_scale_inv``, ``model.embed_tokens.weight``,
    ``lm_head.weight``. This pass renames keys, fuses split projections that the
    model represents as one tensor, and synthesizes default values for params
    the model has but the checkpoint does not (so the existing loader's strict
    key lookup does not raise).

    Caveats — limitations carried as TODOs (kept here so future readers can
    audit them in one place rather than chasing comments):
      * ``self_attn.indexer.wk.weight`` and ``self_attn.indexer.k_norm.{weight,bias}``
        are zero-filled — V4 indexer's k path is served by the compressor, so
        the base ``Indexer.wk`` / ``k_norm`` are unused at forward time.
      * Routed experts can use either FP8 block scales or packed MXFP4/NVFP4
        layouts. When ``routed_moe_scale_names`` is supplied by the loader, each
        layer uses its configured suffix (supporting MTP-only and scale-only
        partial buckets); otherwise the first expert weight under ``layers.``
        (or ``mtp.`` for MTP keys) selects the suffix.
      * ``self_attn.o_a_proj`` is loaded by the DeepSeek-V4 loader because it
        is a direct MLA parameter, not a child Linear module.
      * ``mtp.0.head.weight`` is dropped — DeepSeekV4MTP reuses the main
        ``lm_head`` via ``shared_head``. Flash omits this key entirely; Flash-Base
        carries it but matches the main head, so we let the main head win.
    """
    mtp_layer_prefix = f"model.layers.{num_hidden_layers}"
    body_fallback_scale = _get_deepseek_v4_routed_moe_scale_name(weights, "layers.")
    mtp_fallback_scale = _get_deepseek_v4_routed_moe_scale_name(weights, "mtp.")
    if mtp_fallback_scale == "weight_scale_inv" and body_fallback_scale == "weight_scale":
        mtp_fallback_scale = body_fallback_scale

    def _scale_name_for_layer(layer_idx: int, *, is_mtp: bool = False) -> str:
        if routed_moe_scale_names and layer_idx in routed_moe_scale_names:
            return routed_moe_scale_names[layer_idx]
        return mtp_fallback_scale if is_mtp else body_fallback_scale

    def _rename_layer_subkey(rest: str, scale_name: str) -> Optional[str]:
        # rest examples: "attn_norm.weight", "ffn_norm.weight",
        # "hc_attn_fn", "attn.wkv.weight", "ffn.experts.0.w1.weight"
        if rest == "attn_norm.weight":
            return "input_layernorm.weight"
        if rest == "ffn_norm.weight":
            return "post_attention_layernorm.weight"
        # ``hc_attn_*`` and ``hc_ffn_*`` are loaded by ``load_flat_hc_weights``
        # which builds the lookup key as ``f"{stem}_{a}"`` with the parent
        # module path as the stem (e.g. ``model.layers.0.hc_attn_fn``). Pass
        # the flat-underscore form through unchanged so that lookup succeeds.
        if rest.startswith("hc_attn_") or rest.startswith("hc_ffn_"):
            return rest
        if rest.startswith("attn."):
            return f"self_attn.{_rename_deepseek_v4_attn_subkey(rest[len('attn.') :])}"
        if rest.startswith("ffn."):
            new_sub = _rename_deepseek_v4_ffn_subkey(rest[len("ffn.") :], scale_name)
            return f"mlp.{new_sub}"
        return rest

    out: Dict[str, torch.Tensor] = {}
    # Pending fusions: collected first, materialized at the end so we don't
    # depend on iteration order.
    compressor_split: Dict[str, Dict[str, torch.Tensor]] = {}

    def _record_compressor_part(model_key: str, part: str, tensor: torch.Tensor):
        # model_key looks like "...self_attn.compressor.<part>.weight" or with
        # ".indexer.compressor.". Strip trailing ".<part>.weight" → ".<part>"
        # is wgate or wkv; we want a stable "fusion bucket" key that ends at
        # the parent compressor.
        bucket = model_key.rsplit(f".{part}.", 1)[0]
        compressor_split.setdefault(bucket, {})[part] = tensor

    def _emit_or_collect(model_key: str, tensor: torch.Tensor, scale_name: str):
        """Route a (model_key, tensor) pair and collect compressor fusions."""
        if ".compressor." in model_key and (
            model_key.endswith(".wkv.weight") or model_key.endswith(".wgate.weight")
        ):
            part = "wkv" if model_key.endswith(".wkv.weight") else "wgate"
            _record_compressor_part(model_key, part, tensor)
            return
        tensor = _maybe_view_deepseek_v4_routed_moe_tensor(model_key, tensor, scale_name)
        out[model_key] = tensor
        # Hopper's W4A16 MXFP4 loader consumes the legacy suffix, while the
        # Blackwell loaders consume the canonical suffix. Both keys reference
        # the same packed E8M0 scale tensor.
        if ".mlp.experts." in model_key and model_key.endswith(".weight_scale"):
            out[f"{model_key}_inv"] = tensor

    for k, v in weights.items():
        # Top-level keys that don't go through the layer/mtp branches.
        if k == "embed.weight":
            out["model.embed_tokens.weight"] = v
            continue
        if k == "head.weight":
            out["lm_head.weight"] = v
            continue
        if k == "norm.weight":
            out["model.norm.weight"] = v
            continue
        if k.startswith("hc_head_"):
            # ``load_flat_hc_weights`` looks up ``f"{stem}_{a}"`` with stem set
            # to the module's full name path (``model.hc_head``). Emit the flat
            # checkpoint key under the parent prefix so the lookup matches.
            out[f"model.{k}"] = v
            continue

        # mtp.0.head.weight is intentionally dropped (Flash-Base only); see
        # docstring caveats.
        if k == "mtp.0.head.weight":
            continue

        # mtp.0.* — route to model.layers.{num_hidden_layers}.*
        if k.startswith("mtp.0."):
            rest = k[len("mtp.0.") :]
            # MTP-only keys: enorm, hnorm map directly; norm maps to
            # shared_head.norm; hc_head_* maps under shared_head; e_proj /
            # h_proj are loaded as two separate Linear modules (no fused
            # eh_proj on the MTP layer).
            if rest in ("enorm.weight", "hnorm.weight"):
                out[f"{mtp_layer_prefix}.{rest}"] = v
                continue
            if rest == "norm.weight":
                out[f"{mtp_layer_prefix}.shared_head.norm.weight"] = v
                continue
            if rest.startswith("hc_head_"):
                # The MTP HCHead is wired at ``...shared_head.hc_head``, so
                # ``load_flat_hc_weights`` matches ``names[-1] == "hc_head"``
                # first and computes ``stem = ".".join(names)`` with the full
                # module path. Emit at that full path with the flat suffix
                # so the lookup matches.
                out[f"{mtp_layer_prefix}.shared_head.{rest}"] = v
                continue
            for proj in ("e_proj", "h_proj"):
                if rest.startswith(f"{proj}."):
                    suffix = rest[len(f"{proj}.") :]
                    if suffix == "scale":
                        suffix = "weight_scale_inv"
                    out[f"{mtp_layer_prefix}.{proj}.{suffix}"] = v
                    break
            else:
                # General per-layer transform reused for the MTP layer.
                mtp_scale_name = _scale_name_for_layer(num_hidden_layers, is_mtp=True)
                new_rest = _rename_layer_subkey(rest, mtp_scale_name)
                if new_rest is None:
                    continue
                _emit_or_collect(f"{mtp_layer_prefix}.{new_rest}", v, mtp_scale_name)
            continue

        # layers.<i>.* — route to model.layers.<i>.*
        if k.startswith("layers."):
            parts = k.split(".", 2)
            if len(parts) < 3:
                continue
            layer_idx, rest = parts[1], parts[2]
            layer_scale_name = _scale_name_for_layer(int(layer_idx))
            new_rest = _rename_layer_subkey(rest, layer_scale_name)
            if new_rest is None:
                continue
            _emit_or_collect(f"model.layers.{layer_idx}.{new_rest}", v, layer_scale_name)
            continue

        # Anything else: pass through. This catches future top-level keys
        # added by the upstream release without silently dropping them.
        out[k] = v

    # Materialize compressor wkv_gate fusion: model has a single Linear with
    # out_features = state_dim * 2; checkpoint splits it as `wkv` (kv half)
    # and `wgate` (gate half). Concatenating wkv first matches the order the
    # compressor kernels expect (kv_score = [kv | gate]).
    for bucket, parts in compressor_split.items():
        if "wkv" not in parts or "wgate" not in parts:
            # Emit the halves under their own names. For DeepSeek-V4.1 this is
            # the *expected* path, not a degraded one: a ratio-1 owner (layer 20
            # in the release) compresses with a plain `norm(wkv(x))` and has no
            # gate at all, so `DeepseekV41Compressor` registers a bare `wkv`
            # Linear and deletes `wkv_gate`. Emitting `<bucket>.wkv.weight` is
            # what that module asks for. Measured against the released
            # checkpoint: 4 kv sources, 4 `wkv`, 3 `wgate`.
            #
            # For any other shape of partial -- a pooling owner missing its gate,
            # say -- this still emits what exists, so the loader reports the
            # specific absent key rather than a silent shape mismatch on a
            # concatenation that never happened.
            for name, tensor in parts.items():
                out[f"{bucket}.{name}.weight"] = tensor
            continue
        out[f"{bucket}.wkv_gate.weight"] = torch.cat([parts["wkv"], parts["wgate"]], dim=0)

    return out


def _has_raw_deepseek_v4_keys(weights: Dict) -> bool:
    """Return True if ``weights`` contains un-remapped DS-V4/V4.1 checkpoint keys."""
    return any(
        k in ("embed.weight", "head.weight", "norm.weight")
        or k.startswith(("layers.", "mtp.", "hc_head_"))
        for k in weights
    )


def _is_forced_full_moe_method(module: nn.Module) -> bool:
    """Return True for MXFP4 MoE methods that copy in place on whole-layer loads."""
    quant_method = getattr(module, "quant_method", None) or getattr(
        getattr(module, "backend", None), "quant_method", None
    )
    if quant_method is None:
        return False
    from ..moe.fused_moe.quantization import MXFP4WeightFusedMoEMethod, WFP4A16FusedMoEMethod

    return isinstance(quant_method, (MXFP4WeightFusedMoEMethod, WFP4A16FusedMoEMethod))


def _call_child_load_weights(
    module: nn.Module, weight_groups: List[Dict], *, allow_partial_loading: bool = False
) -> None:
    """Forward ``allow_partial_loading`` to child loaders that support it.

    MXFP4 MoE backends (``MXFP4WeightFusedMoEMethod`` / ``WFP4A16FusedMoEMethod``)
    do not implement partial expert subsets; local expert weights are staged
    across partial buckets by ``_stage_forced_full_moe_weights`` and loaded via
    their in-place full-layer path once complete.
    """
    if (
        allow_partial_loading
        and "allow_partial_loading" in inspect.getfullargspec(module.load_weights).args
        and not _is_forced_full_moe_method(module)
    ):
        module.load_weights(weights=weight_groups, allow_partial_loading=True)
        return
    module.load_weights(weights=weight_groups)


class DeepseekV4WeightLoader:
    # Subclass hook: rewrites raw checkpoint keys to the model's parameter names.
    # V4.1 renames a different set of modules and has to dequantize its block-32
    # fp8 dense weights first, so it overrides this (see ``modeling_deepseekv41``).
    remap_checkpoint_keys = staticmethod(_remap_deepseek_v4_checkpoint_keys)

    def __init__(self, model, is_draft_model: bool = False):
        self.model = model
        self.config = model.config
        self.model_config = model.model_config
        self.is_draft_model = is_draft_model

    def _build_routed_moe_scale_names(self) -> Dict[int, str]:
        return _routed_moe_scale_names_from_model_config(
            self.model_config,
            num_hidden_layers=int(getattr(self.config, "num_hidden_layers", 0)),
            num_mtp_layers=int(getattr(self.config, "num_nextn_predict_layers", 1) or 1),
        )

    def _stage_forced_full_moe_weights(
        self, stage_key: str, module: nn.Module, module_weights: Dict
    ) -> Optional[Dict]:
        """Stage local MXFP4 MoE weights across partial buckets until a full layer is ready.

        Non-local experts are discarded before staging. Once every expected
        weight and scale for ``initial_local_expert_ids`` has arrived, returns
        the complete local-expert dict and clears the staged entry.
        """
        from ..moe.fused_moe.quantization import (
            W4A8MXFP4FP8CutlassFusedMoEMethod,
            W4A8MXFP4FP8TRTLLMGenFusedMoEMethod,
            WFP4A16FusedMoEMethod,
        )

        local_ids = getattr(module, "initial_local_expert_ids", None)
        if local_ids is None:
            local_ids = getattr(getattr(module, "backend", None), "initial_local_expert_ids", ())
        needed_ids = set(local_ids)
        if not needed_ids:
            return module_weights
        quant_method = getattr(module, "quant_method", None) or getattr(
            getattr(module, "backend", None), "quant_method", None
        )
        load_balancer = getattr(module, "layer_load_balancer", None)
        if (
            load_balancer is not None
            and hasattr(quant_method, "need_load_shared_weights")
            and quant_method.need_load_shared_weights(module)
        ):
            needed_ids.update(load_balancer.get_load_expert_ids())
        scale_suffix = (
            "weight_scale_inv"
            if isinstance(quant_method, WFP4A16FusedMoEMethod)
            else "weight_scale"
        )
        unused_scale_suffix = (
            "weight_scale" if scale_suffix == "weight_scale_inv" else "weight_scale_inv"
        )
        needs_all_input_scales = isinstance(
            quant_method,
            (W4A8MXFP4FP8CutlassFusedMoEMethod, W4A8MXFP4FP8TRTLLMGenFusedMoEMethod),
        )
        num_experts = int(
            getattr(module, "num_experts", 0)
            or getattr(getattr(module, "backend", None), "num_experts", 0)
            or 0
        )
        local_weights = {}
        for k, v in module_weights.items():
            head = k.split(".", 1)[0]
            if not head.isdigit():
                continue
            eid = int(head)
            if eid in needed_ids and not k.endswith(f".{unused_scale_suffix}"):
                local_weights[k] = v
            elif needs_all_input_scales and k.endswith(".input_scale") and 0 <= eid < num_experts:
                local_weights[k] = v
        if not local_weights:
            return None
        expected = [
            f"{eid}.{proj}.{kind}"
            for eid in sorted(needed_ids)
            for proj in ("w1", "w2", "w3")
            for kind in ("weight", scale_suffix)
        ]
        if needs_all_input_scales and num_experts > 0:
            expected.extend(
                f"{eid}.{proj}.input_scale"
                for eid in range(num_experts)
                for proj in ("w1", "w2", "w3")
            )
        moe_staging = self.model.__dict__.setdefault("_v4_partial_moe_staging", {})
        if stage_key not in moe_staging and all(k in local_weights for k in expected):
            return local_weights
        bucket = moe_staging.setdefault(stage_key, {})
        for k, v in local_weights.items():
            t = v if isinstance(v, torch.Tensor) else v[:]
            bucket[k] = t.detach().to(device="cpu", copy=True)
        if all(k in bucket for k in expected):
            return moe_staging.pop(stage_key)
        return None

    def load_weights(
        self,
        weights: Dict,
        skip_modules: List[str] = [],
        allow_partial_loading: bool = False,
    ) -> None:
        """Load checkpoint weights into ``self.model``.

        Args:
            weights: Mapping of raw or HF-style checkpoint keys to tensors or slices.
            skip_modules: Substring patterns for module paths to skip.
            allow_partial_loading: If True, accept an incomplete bucket of weights for
                incremental refit; absent modules are skipped and split MXFP4 MoE
                local-expert weights are staged on CPU until each layer is complete.
        """
        # Opt-in WAR (TRTLLM_PINNED_WEIGHT_STAGING=1) for drivers where
        # pageable H2D copies stall during weight loading; staging buffers
        # are freed on scope exit. See pinned_weight_staging.py.
        from tensorrt_llm._torch import pinned_weight_staging

        with pinned_weight_staging.staging_scope():
            return self._load_weights_impl(
                weights, skip_modules=skip_modules, allow_partial_loading=allow_partial_loading
            )

    def _load_weights_impl(
        self,
        weights: Dict,
        skip_modules: List[str] = [],
        allow_partial_loading: bool = False,
    ) -> None:
        # If the checkpoint uses raw DS-V4 keys (layers.X.attn.wkv.weight,
        # mtp.0.*, embed.weight, head.weight, norm.weight, hc_head_*), rewrite
        # them to the model's named-parameter keys before iterating modules;
        # HF-style checkpoints use "model.*" / "lm_head.*" and skip this branch.
        if _has_raw_deepseek_v4_keys(weights):
            remap_kwargs: Dict[str, Any] = {
                "num_hidden_layers": self.config.num_hidden_layers,
                "kv_lora_rank": self.config.kv_lora_rank,
            }
            if (
                "routed_moe_scale_names"
                in inspect.getfullargspec(self.remap_checkpoint_keys).kwonlyargs
            ):
                remap_kwargs["routed_moe_scale_names"] = self._build_routed_moe_scale_names()
            remapped_weights = self.remap_checkpoint_keys(weights, **remap_kwargs)
            weights = ConsumableWeightsDict.take_ownership(weights, remapped_weights)
            if not allow_partial_loading:
                # Synthesize defaults (with correct shape pulled from the model)
                # for parameters the model has but the V4 checkpoint omits. We do
                # this in one place vs scattering zero-fills through the per-
                # module branches so the missing-key contract is auditable here.
                #   indexer.k_norm.weight     → ones
                #   indexer.k_norm.bias       → zeros
                #   indexer.wk.weight         → zeros (V4 indexer's k path is
                #                                served by compressor; wk unused)
                _ones_suffixes = ("self_attn.indexer.k_norm.weight",)
                _zeros_suffixes = (
                    "self_attn.indexer.k_norm.bias",
                    "self_attn.indexer.wk.weight",
                )
                model_params = dict(self.model.named_parameters())
                for pname, p in model_params.items():
                    if pname in weights:
                        continue
                    if any(pname.endswith(s) for s in _ones_suffixes):
                        weights[pname] = torch.ones_like(p, device="cpu")
                    elif any(pname.endswith(s) for s in _zeros_suffixes):
                        weights[pname] = torch.zeros_like(p, device="cpu")

        def requantize_weight_with_new_scale(
            weight, weight_scale, old_scale_2, new_scale_2, device
        ):
            """
            Dequantize FP4 weights and requantize with a new scale.

            Args:
                weight: FP4 quantized weight tensor 2D [,]
                weight_scale: FP8 per-block scaling factors
                old_scale_2: original global scale (amax/(448*6))
                new_scale_2: new global scale (amax/(448*6))
                device: target device for computation

            Returns:
                (requantized_weight, new_weight_scale)
            """
            # Remember original dtype of weight_scale
            original_scale_dtype = weight_scale.dtype
            original_scale_shape = weight_scale.shape

            # Dequantize
            dequant_shape = (weight.shape[0], weight.shape[1] * 2)
            weight_dequant = (
                torch.ops.tensorrt_llm.e2m1_and_ufp8sf_scale_to_float_v2(
                    weight.contiguous(),
                    weight_scale.flatten().view(fp4_utils.float4_sf_dtype).contiguous(),
                    old_scale_2,
                    16,
                    1,
                    True,
                )
                .to(dtype=torch.bfloat16)
                .reshape(dequant_shape)
            )

            # Requantize using the new_scale_2
            weight_requant, weight_scale_requant = torch.ops.trtllm.fp4_quantize(
                weight_dequant.to(device),
                1.0 / new_scale_2.to(device),
                16,  # scaling_vector_size
                False,
            )

            # Ensure the returned scale has the same dtype as the input scale
            return weight_requant.cpu(), weight_scale_requant.reshape(original_scale_shape).view(
                original_scale_dtype
            ).cpu()

        def rename_moe_weight(weights: Dict, rename_rules: Dict):
            result = {}
            for key, value in weights.items():
                new_key = key
                for old, new in rename_rules.items():
                    new_key = new_key.replace(old, new)
                result[new_key] = value
            return result

        ## Prepare weights for TP
        def split(v, tp_size, idx, dim=0):
            if tp_size == 1:
                return v
            if len(v.shape) == 1:
                return torch.chunk(v, tp_size)[idx].contiguous()
            return torch.chunk(v, tp_size, dim=dim)[idx].contiguous()

        def split_matrix_tp(v, tensor_parallel, rank, dim):
            return split(v, tensor_parallel, rank, dim=dim)

        def load_kv_b_proj_and_k_b_proj_trans(module_name: str, is_scale: bool) -> torch.Tensor:
            weight_name = "weight" if not is_scale else "weight_scale_inv"
            local_qk_nope_head_dim = qk_nope_head_dim if not is_scale else qk_nope_head_dim // 128
            local_v_head_dim = v_head_dim if not is_scale else v_head_dim // 128
            local_kv_lora_rank = kv_lora_rank if not is_scale else kv_lora_rank // 128

            kv_b_proj = weights[f"{module_name}.{weight_name}"][:].unflatten(
                0,
                [
                    num_heads,
                    local_qk_nope_head_dim + local_v_head_dim,
                ],
            )

            if not self.model_config.mapping.enable_attention_dp:
                kv_b_proj = split_matrix_tp(kv_b_proj, tp_size, tp_rank, 0)
            k_nope_weight, v_weight = kv_b_proj.split(
                [local_qk_nope_head_dim, local_v_head_dim],
                dim=1,
            )
            weight_divisor = 1 if self.model_config.mapping.enable_attention_dp else tp_size
            local_num_heads = num_heads // weight_divisor

            k_nope_weight_trans = k_nope_weight.transpose(2, 1).contiguous()

            kv_b_proj = torch.concat(
                [
                    k_nope_weight.reshape(
                        local_num_heads * local_qk_nope_head_dim, local_kv_lora_rank
                    ),
                    v_weight.reshape(local_num_heads * local_v_head_dim, local_kv_lora_rank),
                ],
                dim=0,
            )

            return kv_b_proj, k_nope_weight_trans

        def load_kv_b_proj_and_k_b_proj_trans_dequant(module_name: str) -> torch.Tensor:
            weight_name = "weight"
            local_qk_nope_head_dim = qk_nope_head_dim
            local_v_head_dim = v_head_dim
            local_kv_lora_rank = kv_lora_rank

            kv_b_proj = weights[f"{module_name}.{weight_name}"][:].cuda()

            weight_name = "weight_scale_inv"
            kv_b_proj_scale = weights[f"{module_name}.{weight_name}"][:].cuda()

            kv_b_proj = weight_dequant(kv_b_proj, kv_b_proj_scale)
            kv_b_proj = kv_b_proj.unflatten(
                0,
                [
                    num_heads,
                    local_qk_nope_head_dim + local_v_head_dim,
                ],
            )
            if not self.model_config.mapping.enable_attention_dp:
                kv_b_proj = split_matrix_tp(kv_b_proj, tp_size, tp_rank, 0)
            k_nope_weight, v_weight = kv_b_proj.split(
                [local_qk_nope_head_dim, local_v_head_dim],
                dim=1,
            )
            weight_divisor = 1 if self.model_config.mapping.enable_attention_dp else tp_size
            local_num_heads = num_heads // weight_divisor

            k_nope_weight_trans = k_nope_weight.transpose(2, 1).contiguous()

            kv_b_proj = torch.concat(
                [
                    k_nope_weight.reshape(
                        local_num_heads * local_qk_nope_head_dim, local_kv_lora_rank
                    ),
                    v_weight.reshape(local_num_heads * local_v_head_dim, local_kv_lora_rank),
                ],
                dim=0,
            )

            return kv_b_proj, k_nope_weight_trans

        def load_o_a_proj(module_name: str, module) -> None:
            weight_name = f"{module_name}.o_a_proj"
            o_a_proj = weights[weight_name][:].unflatten(
                0,
                [
                    module.num_groups,
                    module.o_lora_rank,
                ],
            )

            scale_name = f"{weight_name}.weight_scale_inv"
            o_a_proj_scale = weights.get(scale_name)
            if o_a_proj_scale is not None:
                o_a_proj_scale = o_a_proj_scale[:].unflatten(
                    0,
                    [
                        module.num_groups,
                        module.o_lora_rank // 128,
                    ],
                )
            elif o_a_proj.dtype == torch.float8_e4m3fn:
                raise KeyError(f"Missing FP8 block scale for {weight_name}")

            if not self.model_config.mapping.enable_attention_dp:
                o_a_proj = split_matrix_tp(o_a_proj, tp_size, tp_rank, 0)
                if o_a_proj_scale is not None:
                    o_a_proj_scale = split_matrix_tp(o_a_proj_scale, tp_size, tp_rank, 0)

            # Skip BF16 dequant when the architecture-specific CuTe DSL BMM
            # consumes the native FP8 weight directly.
            if o_a_proj_scale is not None and module.o_a_proj.dtype != torch.float8_e4m3fn:
                o_a_proj = weight_dequant(
                    o_a_proj.reshape(-1, o_a_proj.shape[-1]).contiguous().cuda(),
                    o_a_proj_scale.reshape(-1, o_a_proj_scale.shape[-1]).contiguous().cuda(),
                ).view(o_a_proj.shape)

            module.o_a_proj.data.copy_(
                o_a_proj.reshape(module.o_a_proj.shape).to(module.o_a_proj.dtype)
            )

            if getattr(module, "o_a_proj_scale", None) is not None and o_a_proj_scale is not None:
                module.o_a_proj_scale.data.copy_(
                    o_a_proj_scale.reshape(module.o_a_proj_scale.shape)
                )

            if getattr(module, "o_a_proj_dequant", None) is not None and o_a_proj_scale is not None:
                module.o_a_proj_dequant.data.copy_(
                    o_a_proj.reshape(module.o_a_proj_dequant.shape).to(
                        module.o_a_proj_dequant.dtype
                    )
                )

        def split_kv_b_proj(kv_b_proj: torch.Tensor, is_scale: bool) -> torch.Tensor:
            local_qk_nope_head_dim = qk_nope_head_dim if not is_scale else qk_nope_head_dim // 128
            local_v_head_dim = v_head_dim if not is_scale else v_head_dim // 128

            weight_divisor = 1 if self.model_config.mapping.enable_attention_dp else tp_size
            local_num_heads = num_heads // weight_divisor

            k_b_proj, v_b_proj = kv_b_proj.split(
                [local_num_heads * local_qk_nope_head_dim, local_num_heads * local_v_head_dim],
                dim=0,
            )
            k_b_proj = k_b_proj.view([local_num_heads, local_qk_nope_head_dim, -1])
            v_b_proj = v_b_proj.view([local_num_heads, local_v_head_dim, -1])

            if cp_size > 1:
                local_cp_heads = local_num_heads // cp_size
                k_b_proj = k_b_proj[cp_rank * local_cp_heads : (cp_rank + 1) * local_cp_heads]
                v_b_proj = v_b_proj[cp_rank * local_cp_heads : (cp_rank + 1) * local_cp_heads]

            return k_b_proj, v_b_proj

        is_lite = self.config.q_lora_rank is None
        num_heads = self.config.num_attention_heads
        qk_nope_head_dim = getattr(self.config, "qk_nope_head_dim", None)
        v_head_dim = getattr(self.config, "v_head_dim", getattr(self.config, "head_dim", None))
        kv_lora_rank = getattr(self.config, "kv_lora_rank", None)

        tp_rank = self.model_config.mapping.tp_rank
        tp_size = self.model_config.mapping.tp_size
        cp_rank = self.model_config.mapping.cp_rank
        cp_size = self.model_config.mapping.cp_size

        params_map = {"gate_up_proj": ["gate_proj", "up_proj"]}
        all_named_modules = dict(self.model.named_modules())

        can_mark_consumed = isinstance(weights, ConsumableWeightsDict)
        ckpt_num_nextn_predict_layers = getattr(
            self.config, "_ckpt_num_nextn_predict_layers", None
        ) or getattr(self.config, "num_nextn_predict_layers", None)
        model_nextn_predict_layers = getattr(self.config, "num_nextn_predict_layers", None) or 0
        has_shared_mtp_weights = (
            model_nextn_predict_layers > (ckpt_num_nextn_predict_layers or 0) > 0
        )

        def pageout_previous_moe_layer() -> None:
            """Release file-backed pages after the previous MoE layer load."""
            torch.cuda.synchronize()
            pageout_file_backed_regions(".safetensors", mode="dontneed")

        def load_flat_hc_weights(module, names: List[str]) -> bool:
            """Load mHC / HCHead from flat ckpt keys: ``<stem>_{fn,base,scale}``.

            V4 / DeepSeek-V4 checkpoints store these as flat names (e.g.
            ``hc_attn_fn``) rather than structured (``hc_attn.fn``).
            ``shared_head.hc_head`` (MTP) is rewritten to flat ``hc_head_*``
            under the same parent.
            """
            if names[-1] in ("hc_attn", "hc_ffn", "hc_head"):
                stem = ".".join(names)
            elif names[-2:] == ["shared_head", "hc_head"]:
                stem = ".".join(names[:-2] + ["hc_head"])
            else:
                return False
            keys = {a: f"{stem}_{a}" for a in ("fn", "base", "scale")}
            present = {attr: key for attr, key in keys.items() if key in weights}
            if not present or (not allow_partial_loading and len(present) != len(keys)):
                return False
            for attr, key in present.items():
                getattr(module, attr).data.copy_(weights[key][:])
            return True

        sink_loaded_attns: set[int] = set()
        sink_candidate_attns: list[tuple[str, nn.Module]] = []

        for name, module in tqdm(all_named_modules.items(), desc="Loading weights"):
            if name.startswith("draft_model"):
                continue
            orig_name = name
            if name.endswith("experts.backend"):
                # Bound the resident file cache at one MoE layer instead of
                # allowing it to accumulate for the entire checkpoint.
                #
                # Static EPLB makes this worse -- it permutes experts across the
                # checkpoint, so every EP rank faults pages from many safetensors
                # shards -- but it is not what makes the page-out necessary. The
                # mmap'd shards are never released on any path, so on a node whose
                # RAM is close to the checkpoint size the resident file cache grows
                # until the cgroup OOM-killer fires, EPLB or not. Releasing the
                # consumed mapping (``mark_consumed`` below) is not sufficient on
                # its own: it frees the dict entries, not the file-backed pages.
                pageout_previous_moe_layer()
            names = name.split(".")
            parent_module_name = ".".join(names[:-1])

            if len(module._parameters) <= 0:
                continue
            elif any(skip_module in name for skip_module in skip_modules):
                continue
            else:
                is_shared_mtp_layer = False
                if "model.layers" in name and int(names[2]) >= self.config.num_hidden_layers:
                    is_shared_mtp_layer = has_shared_mtp_weights
                    mtp_layer_idx = int(names[2]) - self.config.num_hidden_layers
                    names[2] = str(
                        mtp_layer_idx % self.config.num_nextn_predict_layers
                        + self.config.num_hidden_layers
                    )
                    name = ".".join(names)
                mark_consumed = can_mark_consumed and not is_shared_mtp_layer
                if names[-1] == "kv_b_proj":
                    if allow_partial_loading and f"{name}.weight" not in weights:
                        continue
                    # TODO: remove weight_dequant after enabling fp8_bmm
                    dequant_kv_b_proj = (
                        self.model_config.quant_config.is_module_excluded_from_quantization(
                            names[-1]
                        )
                    )
                    if dequant_kv_b_proj:
                        kv_b_proj, k_b_proj_trans = load_kv_b_proj_and_k_b_proj_trans_dequant(name)
                    else:
                        kv_b_proj, k_b_proj_trans = load_kv_b_proj_and_k_b_proj_trans(
                            name, is_scale=False
                        )
                    module.weight.data.copy_(kv_b_proj.reshape(module.weight.shape))

                    attn_module = all_named_modules[parent_module_name]
                    _, v_b_proj = split_kv_b_proj(module.weight.data, is_scale=False)
                    attn_module._bind_v_b_proj_weight(v_b_proj)

                    attn_module.k_b_proj_trans.data.copy_(
                        k_b_proj_trans.reshape(attn_module.k_b_proj_trans.shape)
                    )

                    if getattr(module, "weight_scale", None) is not None and not dequant_kv_b_proj:
                        kv_b_proj_scale, k_b_proj_trans_scale = load_kv_b_proj_and_k_b_proj_trans(
                            name, is_scale=True
                        )
                        module.weight_scale.copy_(
                            kv_b_proj_scale.reshape(module.weight_scale.shape)
                        )
                        attn_module.k_b_proj_trans_scale.copy_(
                            k_b_proj_trans_scale.reshape(attn_module.k_b_proj_trans_scale.shape)
                        )

                        _, v_b_proj_scale = split_kv_b_proj(module.weight_scale.data, is_scale=True)
                        attn_module.v_b_proj_scale = nn.Parameter(
                            v_b_proj_scale, requires_grad=False
                        )

                        if attn_module.k_b_proj_trans_dequant is not None:
                            attn_module.k_b_proj_trans_dequant.data.copy_(
                                weight_dequant(
                                    k_b_proj_trans.view(-1, k_b_proj_trans.shape[-1]).cuda(),
                                    k_b_proj_trans_scale.view(
                                        -1, k_b_proj_trans_scale.shape[-1]
                                    ).cuda(),
                                )
                                .view(*attn_module.k_b_proj_trans_dequant.shape)
                                .to(attn_module.k_b_proj_trans_dequant.dtype)
                            )
                        if attn_module.v_b_proj_dequant is not None:
                            attn_module.v_b_proj_dequant.data.copy_(
                                weight_dequant(
                                    v_b_proj.view(-1, v_b_proj.shape[-1]).cuda(),
                                    v_b_proj_scale.view(-1, v_b_proj_scale.shape[-1]).cuda(),
                                )
                                .view(*attn_module.v_b_proj_dequant.shape)
                                .to(attn_module.v_b_proj_dequant.dtype)
                            )
                    if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                        weights.mark_consumed(name)
                elif names[-1] == "kv_a_proj_with_mqa":
                    parent_prefix = ".".join(names[:-1])
                    kv_a_w_key = f"{parent_prefix}.kv_a_proj_with_mqa.weight"
                    q_a_w_key = f"{parent_prefix}.q_a_proj.weight"
                    kv_a_s_key = f"{parent_prefix}.kv_a_proj_with_mqa.weight_scale_inv"
                    q_a_s_key = f"{parent_prefix}.q_a_proj.weight_scale_inv"
                    nvfp4_keys = (
                        f"{parent_prefix}.kv_a_proj_with_mqa.input_scale",
                        f"{parent_prefix}.kv_a_proj_with_mqa.weight_scale",
                        f"{parent_prefix}.kv_a_proj_with_mqa.weight_scale_2",
                        *(
                            ()
                            if is_lite
                            else (
                                f"{parent_prefix}.q_a_proj.input_scale",
                                f"{parent_prefix}.q_a_proj.weight_scale",
                                f"{parent_prefix}.q_a_proj.weight_scale_2",
                            )
                        ),
                    )
                    if allow_partial_loading:
                        any_present = any(
                            k in weights
                            for k in (
                                kv_a_w_key,
                                kv_a_s_key,
                                *(() if is_lite else (q_a_w_key, q_a_s_key)),
                                *nvfp4_keys,
                            )
                        )
                        if not any_present:
                            continue
                    nvfp4_fused_a = (
                        getattr(module, "has_nvfp4", False)
                        if allow_partial_loading
                        else (
                            self.model_config.get_quant_config().layer_quant_mode.has_nvfp4()
                            and weights[kv_a_w_key].dtype == fp4_utils.float4_e2m1x2
                            and weights[q_a_w_key].dtype == fp4_utils.float4_e2m1x2
                        )
                    )
                    q_a_proj = q_a_proj_scale = q_a_proj_scale_2 = None
                    if nvfp4_fused_a:
                        if allow_partial_loading:
                            req_nvfp4 = (
                                kv_a_w_key,
                                *(() if is_lite else (q_a_w_key,)),
                                *nvfp4_keys,
                            )
                            missing_nvfp4 = [k for k in req_nvfp4 if k not in weights]
                            if missing_nvfp4:
                                raise ValueError(
                                    f"DeepSeek-V4 NVFP4 partial load for {name!r} requires the "
                                    f"complete fused q_a/kv_a group; missing {missing_nvfp4}"
                                )
                        ########### input_scale
                        kv_a_proj_with_mqa_input_scale = weights[
                            f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.input_scale"
                        ]
                        if not is_lite:
                            q_a_proj_input_scale = weights[
                                f"{'.'.join(names[:-1])}.q_a_proj.input_scale"
                            ]
                            assert kv_a_proj_with_mqa_input_scale == q_a_proj_input_scale, (
                                "kv_a_proj_with_mqa.input_scale and q_a_proj.input_scale should be the same"
                            )
                        # modelopt ckpt stores amax/(448*6), convert to (448*6)/amax
                        shared_input_scale = kv_a_proj_with_mqa_input_scale
                        module.input_scale.data.copy_(1.0 / shared_input_scale)
                        E2M1_MAX = 6.0
                        module.inv_input_scale.data.copy_(module.input_scale / E2M1_MAX)
                        ########### weight_scale_2
                        need_requant_kv_a_proj_with_mqa = False
                        need_requant_q_a_proj = False
                        kv_a_proj_with_mqa_scale_2 = weights[
                            f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight_scale_2"
                        ]
                        shared_weight_scale_2 = kv_a_proj_with_mqa_scale_2
                        if not is_lite:
                            q_a_proj_scale_2 = weights[
                                f"{'.'.join(names[:-1])}.q_a_proj.weight_scale_2"
                            ]
                            if kv_a_proj_with_mqa_scale_2 < q_a_proj_scale_2:
                                shared_weight_scale_2 = q_a_proj_scale_2
                                need_requant_kv_a_proj_with_mqa = True
                            elif q_a_proj_scale_2 < kv_a_proj_with_mqa_scale_2:
                                need_requant_q_a_proj = True

                        ########### alpha
                        alpha = shared_input_scale.float() * shared_weight_scale_2.float()
                        module.alpha.data.copy_(alpha)
                        module.scalar_alpha = alpha.item()

                        ########### weights
                        kv_a_proj_with_mqa = weights[kv_a_w_key][:]

                        if not is_lite:
                            q_a_proj = weights[q_a_w_key][:]

                        ########### weight_scale
                        kv_a_proj_with_mqa_scale = weights[
                            f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight_scale"
                        ][:]
                        kv_a_proj_with_mqa_scale = torch.ops.trtllm.block_scale_interleave(
                            kv_a_proj_with_mqa_scale.view(fp4_utils.float4_sf_dtype)
                        )
                        if not is_lite:
                            q_a_proj_scale = weights[
                                f"{'.'.join(names[:-1])}.q_a_proj.weight_scale"
                            ][:]
                            q_a_proj_scale = torch.ops.trtllm.block_scale_interleave(
                                q_a_proj_scale.view(fp4_utils.float4_sf_dtype)
                            )

                        ########### requantize
                        if need_requant_kv_a_proj_with_mqa:
                            # requant kv_a_proj_with_mqa
                            kv_a_proj_with_mqa, kv_a_proj_with_mqa_scale = (
                                requantize_weight_with_new_scale(
                                    kv_a_proj_with_mqa,
                                    kv_a_proj_with_mqa_scale,
                                    kv_a_proj_with_mqa_scale_2,
                                    shared_weight_scale_2,
                                    device=module.weight.device,
                                )
                            )
                        if need_requant_q_a_proj:
                            # requant q_a_proj
                            q_a_proj, q_a_proj_scale = requantize_weight_with_new_scale(
                                q_a_proj,
                                q_a_proj_scale,
                                q_a_proj_scale_2,
                                shared_weight_scale_2,
                                device=module.weight.device,
                            )

                        ########### fuse and load weights
                        if not is_lite:
                            fused_a = torch.cat([q_a_proj, kv_a_proj_with_mqa], dim=0)
                        else:
                            fused_a = kv_a_proj_with_mqa

                        # For DeepseekV32: kv_a_proj_with_mqa is oversized
                        # to include indexer k weights, which is filled in post_load_weights.
                        module.weight.data[0 : fused_a.shape[0]].copy_(fused_a)

                        ########### fuse weight_scale
                        if not is_lite:
                            fused_a_scale = torch.cat(
                                [q_a_proj_scale, kv_a_proj_with_mqa_scale], dim=0
                            )
                        else:
                            fused_a_scale = kv_a_proj_with_mqa_scale
                        # For DeepseekV32: kv_a_proj_with_mqa is oversized
                        # to include indexer k weights, which is filled in post_load_weights.
                        _copy_deepseek_v4_fused_a_weight_scale(module, fused_a, fused_a_scale)
                        module._weights_transformed = False
                        module._output_slice_cache = None
                    elif allow_partial_loading:
                        q_offset = 0 if is_lite else int(self.config.q_lora_rank)
                        if not is_lite and q_a_w_key in weights:
                            q_w = weights[q_a_w_key][:]
                            module.weight.data[: q_w.shape[0]].copy_(q_w)
                        if kv_a_w_key in weights:
                            kv_w = weights[kv_a_w_key][:]
                            module.weight.data[q_offset : q_offset + kv_w.shape[0]].copy_(kv_w)
                        if (not is_lite and q_a_s_key in weights) or kv_a_s_key in weights:
                            assert q_offset % 128 == 0, (
                                f"q_lora_rank ({q_offset}) must be divisible by 128 for partial "
                                "FP8 scale reload"
                            )
                            q_s_offset = q_offset // 128
                            if not is_lite and q_a_s_key in weights:
                                q_s = weights[q_a_s_key][:]
                                module.weight_scale.data[: q_s.shape[0]].copy_(q_s)
                            if kv_a_s_key in weights:
                                kv_s = weights[kv_a_s_key][:]
                                module.weight_scale.data[
                                    q_s_offset : q_s_offset + kv_s.shape[0]
                                ].copy_(kv_s)
                        module._weights_transformed = False
                        module._output_slice_cache = None
                    else:
                        fused_a = weights[kv_a_w_key][:]
                        if not is_lite:
                            q_a_proj = weights[q_a_w_key][:]
                            fused_a = torch.cat([q_a_proj, fused_a], dim=0)

                        if kv_a_s_key in weights:
                            fused_a_scale = weights[kv_a_s_key]
                            if not is_lite:
                                q_a_proj_scale = weights[q_a_s_key][:]
                                fused_a_scale = torch.cat([q_a_proj_scale, fused_a_scale], dim=0)

                            _copy_deepseek_v4_fused_a_weight_scale(module, fused_a, fused_a_scale)
                        # For DeepseekV32: kv_a_proj_with_mqa is oversized
                        # to include indexer k weights, which is filled in post_load_weights.
                        module.weight.data[0 : fused_a.shape[0]].copy_(fused_a)
                        module._weights_transformed = False
                        module._output_slice_cache = None
                    if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                        if (
                            not allow_partial_loading
                            or kv_a_w_key in weights
                            or kv_a_s_key in weights
                        ):
                            weights.mark_consumed(f"{parent_prefix}.kv_a_proj_with_mqa")
                        if not is_lite and (
                            not allow_partial_loading
                            or q_a_w_key in weights
                            or q_a_s_key in weights
                        ):
                            weights.mark_consumed(f"{parent_prefix}.q_a_proj")
                elif names[-1] in params_map:
                    module_weights = []
                    for new_name in params_map[names[-1]]:
                        module_weights.append(
                            filter_weights(".".join(names[:-1] + [new_name]), weights)
                        )
                    if allow_partial_loading and not any(module_weights):
                        continue
                    module.load_weights(
                        weights=module_weights, allow_partial_loading=allow_partial_loading
                    )
                    if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                        for src_name, src_weights in zip(params_map[names[-1]], module_weights):
                            if src_weights:
                                weights.mark_consumed(".".join(names[:-1] + [src_name]))
                elif names[-1] == "experts":
                    module_weights = filter_weights(name, weights)
                    if allow_partial_loading and not module_weights:
                        continue
                    module_weights = rename_moe_weight(
                        module_weights,
                        {
                            "down_proj": "w2",
                            "up_proj": "w3",
                            "gate_proj": "w1",
                        },
                    )
                    if allow_partial_loading and _is_forced_full_moe_method(module):
                        module_weights = self._stage_forced_full_moe_weights(
                            orig_name, module, module_weights
                        )
                        if module_weights is None:
                            if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                                weights.mark_consumed(name)
                            continue
                    _call_child_load_weights(
                        module, [module_weights], allow_partial_loading=allow_partial_loading
                    )
                    if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                        weights.mark_consumed(name)
                elif names[-1] == "backend" and is_moe_weight_owner(module):
                    # Special case: ConfigurableMoE.backend (TRTLLMGenFusedMoE)
                    # Currently saved MoE weights don't include 'backend' in their names.
                    # After MoE refactoring, ConfigurableMoE now has a backend submodule,
                    # and weights loading is done in the backend, so module name includes '.backend'.
                    # We need to use parent module name (without .backend) to match saved weight names.
                    # After MoE refactoring is fully complete, all paths will follow this branch.
                    parent_name = ".".join(names[:-1])
                    module_weights = filter_weights(parent_name, weights)
                    if allow_partial_loading and not module_weights:
                        continue
                    module_weights = rename_moe_weight(
                        module_weights,
                        {
                            "down_proj": "w2",
                            "up_proj": "w3",
                            "gate_proj": "w1",
                        },
                    )
                    if allow_partial_loading and _is_forced_full_moe_method(module):
                        module_weights = self._stage_forced_full_moe_weights(
                            orig_name, module, module_weights
                        )
                        if module_weights is None:
                            if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                                weights.mark_consumed(parent_name)
                            continue
                    _call_child_load_weights(
                        module, [module_weights], allow_partial_loading=allow_partial_loading
                    )
                    if mark_consumed and isinstance(weights, ConsumableWeightsDict):
                        weights.mark_consumed(parent_name)
                elif names[-1] == "self_attn":
                    if f"{name}.o_a_proj" in weights:
                        load_o_a_proj(name, module)
                    attn_sink_key = f"{name}.attn_sink"
                    mqa = getattr(module, "mqa", None)
                    if (
                        not allow_partial_loading
                        and mqa is not None
                        and not name.startswith("draft_model")
                    ):
                        sink_candidate_attns.append((name, module))
                    if attn_sink_key in weights:
                        sink_full = weights[attn_sink_key][:]
                        if not self.model_config.mapping.enable_attention_dp:
                            sink_full = split(sink_full, tp_size, tp_rank)
                        if mqa is not None:
                            existing_sink = getattr(mqa, "attn_sink", None)
                            if existing_sink is None:
                                if allow_partial_loading:
                                    raise ValueError(
                                        f"DeepSeek-V4 partial load cannot add attn_sink to "
                                        f"{name!r}, which was initialized without one"
                                    )
                                target_dev = (
                                    next(module.parameters()).device
                                    if any(True for _ in module.parameters())
                                    else torch.device("cuda", torch.cuda.current_device())
                                )
                                sink_param = nn.Parameter(
                                    sink_full.to(device=target_dev, dtype=torch.float32).clone(),
                                    requires_grad=False,
                                )
                                module.attn_sink = sink_param
                                mqa.attn_sink = sink_param
                            else:
                                existing_sink.data.copy_(
                                    sink_full.to(
                                        device=existing_sink.device, dtype=existing_sink.dtype
                                    )
                                )
                            sink_loaded_attns.add(id(module))
                    continue
                elif names[-1] == "next_layer_layernorm":
                    continue
                elif isinstance(module, (mHC, HCHead)) and load_flat_hc_weights(module, names):
                    continue
                elif names[-1] in ("engram",):
                    # Engram's leaf sub-modules (multi_head_embedding, kv_proj,
                    # short_conv) are visited by this loop in their own right, so
                    # the generic branch below must not run for the container --
                    # it would look for their weights under the container's own
                    # prefix and KeyError. But Engram *does* own two direct
                    # parameters (key_norm_weight / query_norm_weight), and those
                    # have no other owner to load them, so copy them here.
                    # V4-Flash ships no engram tensors at all, so this loop body
                    # is inert for V4 and only fires for V4.1.
                    module_weights = filter_weights(name, weights)
                    for pname, param in module._parameters.items():
                        if param is not None and pname in module_weights:
                            param.data.copy_(module_weights[pname][:])
                    continue
                else:
                    if (
                        allow_partial_loading
                        and hasattr(module, "wkv_gate")
                        and hasattr(module, "state_dim")
                    ):
                        # Raw buckets that split a V4 compressor's wkv/wgate pair emit
                        # lone `<compressor>.wkv.weight` / `.wgate.weight` keys; write
                        # each half into its slice of the fused `wkv_gate.weight`.
                        state_dim = int(module.state_dim)
                        wkv_key = f"{name}.wkv.weight"
                        wgate_key = f"{name}.wgate.weight"
                        if wkv_key in weights:
                            src = weights[wkv_key][:]
                            dst = module.wkv_gate.weight.data[:state_dim]
                            if tuple(src.shape) != tuple(dst.shape):
                                raise ValueError(
                                    f"DeepSeek-V4 partial load shape mismatch for {wkv_key!r}: "
                                    f"{tuple(src.shape)} != {tuple(dst.shape)}"
                                )
                            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                        if wgate_key in weights:
                            src = weights[wgate_key][:]
                            dst = module.wkv_gate.weight.data[state_dim : 2 * state_dim]
                            if tuple(src.shape) != tuple(dst.shape):
                                raise ValueError(
                                    f"DeepSeek-V4 partial load shape mismatch for {wgate_key!r}: "
                                    f"{tuple(src.shape)} != {tuple(dst.shape)}"
                                )
                            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                    module_weights = filter_weights(name, weights)
                    if allow_partial_loading and not module_weights:
                        continue
                    if hasattr(module, "load_weights"):
                        try:
                            _call_child_load_weights(
                                module,
                                [module_weights],
                                allow_partial_loading=allow_partial_loading,
                            )
                        except (AssertionError, KeyError, ValueError) as error:
                            raise RuntimeError(
                                f"Failed loading {name} ({type(module).__name__}); "
                                f"checkpoint fields: {list(module_weights)}"
                            ) from error
                    else:
                        for n, p in module.named_parameters():
                            if allow_partial_loading and n not in module_weights:
                                continue
                            p.data.copy_(module_weights[n][:])

        if not allow_partial_loading:
            # Clear pre-allocated attn_sink on layers whose checkpoint carries no sink.
            for _, attn_mod in sink_candidate_attns:
                if id(attn_mod) not in sink_loaded_attns:
                    attn_mod.mqa.attn_sink = None


@torch.compile(options={"max-autotune": True})
def _get_last_token_states(hidden_states, attn_metadata):
    last_tokens = (
        torch.cumsum(
            attn_metadata.seq_lens_cuda,
            dim=0,
            dtype=torch.long,
        )
        - 1
    )
    return hidden_states[last_tokens]


class DeepseekV4MTPHead(nn.Module):
    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        super().__init__()
        config = model_config.pretrained_config
        self.model_config = model_config

        self.norm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.hc_head = HCHead(config.hc_mult, config.hidden_size)
        self.hc_mult = config.hc_mult
        self.hidden_dim = config.hidden_size

        self.mapping_lm_head_tp = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Linear,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        if not return_context_logits:
            if attn_metadata is not None:
                hidden_states = _get_last_token_states(hidden_states, attn_metadata)
            else:
                hidden_states = hidden_states[-1].unsqueeze(0)

        hidden_states = hidden_states.reshape(-1, self.hc_mult, self.hidden_dim)
        hidden_states = self.hc_head(hidden_states)
        hidden_states = self.norm(hidden_states)

        enable_attention_dp = self.model_config.mapping.enable_attention_dp
        enable_lm_head_tp_in_adp = (
            enable_attention_dp and self.model_config.mapping.enable_lm_head_tp_in_adp
        )

        # Add pre-lm gather logic
        if enable_lm_head_tp_in_adp:
            # ADP + LM TP mode: perform All-Gather before LM_head
            self.mapping_lm_head_tp = create_lm_head_tp_mapping(
                self.model_config.mapping, hidden_states.shape[0]
            )
            hidden_states = allgather(hidden_states, self.mapping_lm_head_tp, dim=0)

        # Temporarily disable gather_output when not in ADP mode or (in ADP mode and LM TP is enabled)
        if not enable_attention_dp or enable_lm_head_tp_in_adp:
            lm_head.gather_output = False
        logits = lm_head(
            hidden_states, mapping_lm_head_tp=self.mapping_lm_head_tp, is_spec_decoding_head=True
        )
        if not enable_attention_dp or enable_lm_head_tp_in_adp:
            lm_head.gather_output = True
        return logits


class DeepseekV4LogitsProcessor(nn.Module):
    # Calls ``lm_head(x)`` once on a 2-D ``[rows, hidden]`` tensor and returns the result
    # untouched when ``keep_lm_head_dtype=True``, so fused target-head closures are safe.
    supports_fused_target_head: bool = True

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        hc_head: Optional[HCHead],
        norm: RMSNorm,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.model_config = model_config
        self.hc_mult = config.hc_mult
        self.hidden_dim = config.hidden_size
        # Keep HCHead and final norm owned by DeepseekV4Model. This processor only
        # borrows them, so checkpoint loading and PP weight removal still happen
        # through the model's normal module tree.
        #
        # ``hc_head=None`` means the model already collapsed the mHC stream and
        # hands us plain ``[N, hidden]`` hidden states (V4.1, whose checkpoint
        # ships no hc_head weights).
        object.__setattr__(self, "_hc_head", hc_head)
        object.__setattr__(self, "_norm", norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Linear,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        """Logits as fp32, or in the LM head's dtype with ``keep_lm_head_dtype``."""
        if not self.model_config.mapping.is_last_pp_rank():
            logits = lm_head(hidden_states)
            return logits if keep_lm_head_dtype else logits.float()

        if not return_context_logits:
            if attn_metadata is not None:
                hidden_states = _get_last_token_states(hidden_states, attn_metadata)
            else:
                hidden_states = hidden_states[-1]

        if self._hc_head is not None:
            hidden_states = hidden_states.reshape(-1, self.hc_mult, self.hidden_dim)
            hidden_states = self._hc_head(hidden_states)
        # V4.1's fused stream close may already have applied the norm.
        if not getattr(attn_metadata, "mhc_final_normalized", False):
            hidden_states = self._norm(hidden_states)
        logits = lm_head(hidden_states)
        return logits if keep_lm_head_dtype else logits.float()


class DeepseekV4Linear(Linear):
    """
    A wrapper around Linear because we may optionally use min-latency kernels depending on input shapes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: torch.dtype = None,
        mapping: Optional[Mapping] = None,
        tensor_parallel_mode: Optional[TensorParallelMode] = None,
        gather_output: bool = False,  # COLUMN parallel only
        quant_config: Optional[QuantConfig] = None,
        weights_loading_config: Optional[WeightsLoadingConfig] = None,
        reduce_output: bool = True,  # ROW parallel only
        skip_create_weights_in_init: bool = False,
        use_custom_cublas_mm: bool = False,
        lora: Optional[LoraLayer] = None,
    ):
        super().__init__(
            in_features,
            out_features,
            bias,
            dtype,
            mapping,
            tensor_parallel_mode,
            gather_output,
            quant_config,
            weights_loading_config,
            reduce_output,
            skip_create_weights_in_init,
            use_custom_cublas_mm,
            lora,
        )

    def apply_linear(
        self,
        input,
        bias,
        lora_params: Optional[dict] | None = None,
        layer_idx: Optional[int] | None = None,
    ):
        num_tokens = input.shape[0]
        if not self.has_any_quant and 1 <= num_tokens <= 16 and not is_sm_120f():
            output = torch.ops.trtllm.dsv3_fused_a_gemm_op(input, self.weight.t(), bias, None)
        else:
            output = super().apply_linear(input, bias, lora_params, layer_idx)
        return output


class DeepseekV4Attention(MLA):
    # Per-layer RoPE selection, overridable by subclasses whose ratio -> RoPE
    # mapping differs (DeepSeek-V4.1). Looked up on the type, so calling it
    # through ``self`` before ``super().__init__()`` is safe.
    _pos_embd_params = staticmethod(_deepseek_v4_pos_embd_params)

    # V4 renormalizes the query per head after ``wq_b``, with no learned gain:
    #
    #     q = self.wq_b(q).unflatten(-1, (n_local_heads, head_dim))
    #     q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
    #
    # (reference ``DeepSeek-V4-Flash/inference/model.py``). V4.1 dropped that
    # line, so the flag is a class attribute rather than a config lookup -- it is
    # an architecture fact, not a tunable, and a subclass that forgets to state
    # it inherits V4's behaviour, which is the safe default for V4 itself.
    q_b_norm_enabled = True

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: Optional[int] = None,
        aux_stream_dict: Optional[Dict[AuxStreamType, torch.cuda.Stream]] = None,
        mapping_with_cp: Optional[Mapping] = None,
        reduce_output: bool = True,
    ):
        config = model_config.pretrained_config
        assert config.qk_rope_head_dim == 64, (
            "DeepseekV4Attention only supports qk_rope_head_dim=64"
        )
        assert config.kv_lora_rank == 448, "DeepseekV4Attention only supports kv_lora_rank=448"
        predicted_tokens_per_seq = (
            model_config.spec_config.tokens_per_gen_step
            if model_config.spec_config is not None
            else 1
        )
        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            predicted_tokens_per_seq=predicted_tokens_per_seq,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=self._pos_embd_params(
                config, model_config, layer_idx, predicted_tokens_per_seq
            ),
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
            aux_stream_dict=aux_stream_dict,
            num_groups=config.o_groups,
            o_lora_rank=config.o_lora_rank,
            mapping_with_cp=mapping_with_cp,
            reduce_output=reduce_output,
            enable_locality_domain_bf16_linear=True,
        )
        # Pre-allocate the local per-head sink buffer before CUDA graph capture so
        # refit updates it in place without changing its device pointer. Full
        # loads clear mqa.attn_sink back to None when a layer has no sink key.
        self.attn_sink = nn.Parameter(
            torch.zeros(self.num_heads_tp, dtype=torch.float32), requires_grad=False
        )
        if getattr(self, "mqa", None) is not None:
            setattr(self.mqa, "attn_sink", self.attn_sink)


class DeepseekV4Gate(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        is_hashed: bool,
        vocab_size: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        fuse_routing_kernel: bool = True,
        apply_routing: bool = False,
        moe_backend: str = "CUTLASS",
        has_vl_bias: bool = False,
        small_m_logit_partials: bool = False,
        use_sm103_low_m: bool = False,
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=dtype), requires_grad=False
        )
        # The model opted into partials from ``router_logit_partials.SMALL_M_MIN_ROWS`` rows.
        self.small_m_logit_partials = small_m_logit_partials
        self.use_sm103_low_m = use_sm103_low_m
        self.moe_backend = moe_backend
        bias_dtype = torch.float32

        self.is_hashed = is_hashed
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.routed_scaling_factor = routed_scaling_factor

        if self.is_hashed:
            # self.tid2eid = nn.Parameter(
            #     torch.empty(vocab_size, top_k, dtype=torch.int32), requires_grad=False
            # )
            # WAR to avoid illegal expert indexes in hashed gating
            self.tid2eid = nn.Parameter(
                torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(vocab_size)])
                .to(torch.int32)
                .contiguous(),
                requires_grad=False,
            )
            self.e_score_correction_bias = None
        else:
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(num_experts, dtype=bias_dtype), requires_grad=False
            )

        # Image selection uses a separate bias and a per-forward mask.
        self.e_score_correction_bias_vl = None
        if has_vl_bias and not self.is_hashed:
            self.e_score_correction_bias_vl = nn.Parameter(
                torch.empty(num_experts, dtype=bias_dtype), requires_grad=False
            )

        assert not apply_routing, "DeepseekV4Gate routing is called inside MoE"

        def fetch_e_score_correction_bias():
            if not self.is_hashed:
                return self.e_score_correction_bias.to(torch.float32)
            else:
                return None

        self._routing_method = DeepSeekV4MoeRoutingMethod(
            top_k=self.top_k,
            n_group=self.n_group,
            topk_group=self.topk_group,
            routed_scaling_factor=self.routed_scaling_factor,
            # Pass a callable to fetch the tensor from DeepseekV4Gate at runtime, ensuring it is on the correct device
            callable_e_score_correction_bias=fetch_e_score_correction_bias,
            callable_tid2eid=lambda: self.tid2eid,
            is_hashed=self.is_hashed,
            callable_e_score_correction_bias_vl=(
                (lambda: self.e_score_correction_bias_vl)
                if self.e_score_correction_bias_vl is not None
                else None
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        partials: bool = False,
        defer: bool = True,
    ) -> Union[torch.Tensor, RouterLogitPartials]:
        """FP32 router logits; with ``partials`` (the caller's MoE routes only in a launch that
        accepts ``RouterLogitPartials``) mid-size token counts get K-chunk partials and eligible
        SM103 large batches defer the router GEMM into the fused route+quant kernel when
        ``defer`` is True and the autotuner is not tuning."""
        if hidden_states.shape[0] == 0:
            # An empty attention-DP peer still joins expert communication, but
            # the router's cuBLAS fallback does not accept an empty GEMM.
            return hidden_states.new_empty((0, self.weight.shape[0]), dtype=torch.float32)
        if partials and router_partials.applies(
            hidden_states, self.weight, small_m=self.small_m_logit_partials
        ):
            return router_partials.router_logit_partials(hidden_states, self.weight)
        if (
            partials
            and defer
            and not self.is_hashed
            and IS_CUTLASS_DSL_AVAILABLE
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
            and hidden_states.shape[0] >= 8192
            and torch.cuda.get_device_capability(hidden_states.device) == (10, 3)
        ):
            from ..autotuner import AutoTuner

            if not AutoTuner.get().is_tuning_mode:
                from ..moe.kernels.blackwell.dsv4_fused_router_quant import (
                    DeferredRouterGemm,
                    supports_fused_router_quant,
                )

                if supports_fused_router_quant(hidden_states, self.weight):
                    return DeferredRouterGemm(hidden_states, self.weight)
        return router_gemm_autotuned(
            hidden_states, self.weight, use_sm103_low_m=self.use_sm103_low_m
        )

    def load_weights(self, weights: List[Dict], allow_partial_loading: bool = False) -> None:
        assert len(weights) == 1
        w = weights[0]
        if not allow_partial_loading or "weight" in w:
            self.weight.copy_(w["weight"][:])

        if self.is_hashed:
            if not allow_partial_loading or "tid2eid" in w:
                self.tid2eid.copy_(w["tid2eid"][:].to(self.tid2eid.dtype))
        else:
            if not allow_partial_loading or "e_score_correction_bias" in w:
                self.e_score_correction_bias.copy_(
                    w["e_score_correction_bias"][:].to(self.e_score_correction_bias.dtype)
                )
            if self.e_score_correction_bias_vl is not None and (
                not allow_partial_loading or "e_score_correction_bias_vl" in w
            ):
                self.e_score_correction_bias_vl.copy_(
                    w["e_score_correction_bias_vl"][:].to(self.e_score_correction_bias_vl.dtype)
                )

    @property
    def routing_method(self) -> DeepSeekV4MoeRoutingMethod:
        return self._routing_method

    def apply(
        self, logits: torch.Tensor, input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # topk routing
        return self.routing_method.apply(logits, input_ids)

    def get_experts_per_token(self):
        return self.routing_method.top_k


# Eager forwards from this many local tokens overlap the shared expert with the routed experts;
# smaller ones lose to SM contention. Below a full 16K chunk so near-full packed chunks qualify,
# above the 8K budgets of the other DeepSeek-V4 configs.
_EAGER_SHARED_EXPERT_OVERLAP_MIN_TOKENS = 12288  # 12K

# Where 128-row weight blocks shard the shared expert over fewer ranks than the TP group (2 of 8 for
# an intermediate of 2304), forwards of up to this many rows run each rank's own 1/tp piece of it
# instead of its replicated shard.
_SHARED_EXPERT_FULL_TP_MAX_ROWS = 64


def _block128_codes(block_scale: torch.Tensor) -> torch.Tensor:
    """UE8M0 codes of FP32 power-of-two 128x128 block scales ``[N/128, K/128]``, one per 32
    columns: ``[N/128, K/32]``."""
    codes = (block_scale.contiguous().view(torch.int32) >> 23) & 0xFF
    return codes.to(torch.uint8).repeat_interleave(4, dim=1)


def full_tp_shared_expert_weights(shared_experts: GatedMLP, piece: int, pieces: int):
    """FP8 weights with per-row UE8M0 scales of piece ``piece`` of ``pieces`` of this rank's
    shared-expert shard: ``(w13 [2P, H], s13 [2P, H/32], w2 [H, P], s2 [H, P/32])``, the piece's
    intermediate zero-padded to P, a multiple of the small-M kernel's 64-wide K step. None
    without compatible scales or for a piece off the 32-column scale grid."""
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    if (
        isinstance(gate_up, Linear)
        and isinstance(down, Linear)
        and isinstance(gate_up.quant_method, FP8BlockScalesK32LinearMethod)
        and isinstance(down.quant_method, FP8BlockScalesK32LinearMethod)
    ):
        if down.weight.shape[1] % (32 * pieces):
            return None
        return k32_shared_piece(
            gate_up.weight,
            pack_k32_scales(gate_up.weight_scale),
            down.weight,
            pack_k32_scales(down.weight_scale),
            piece,
            pieces,
        )
    gate_up_blocks = getattr(gate_up, "weight_scale_block128", None)
    down_blocks = getattr(down, "weight_scale_block128", None)
    inter = down.weight.shape[1]
    size = inter // pieces
    if gate_up_blocks is None or down_blocks is None or inter % pieces or size % 32:
        return None
    padded = (size + 63) // 64 * 64
    start = piece * size
    hidden = down.weight.shape[0]
    device = down.weight.device
    # Byte copies of the E4M3 weights; padding holds zeros, so its scale code (2^0) does not matter.
    w13 = torch.zeros((2 * padded, hidden), dtype=torch.uint8, device=device)
    s13 = torch.full((2 * padded, hidden // 32), 127, dtype=torch.uint8, device=device)
    gate_up_bytes = gate_up.weight.view(torch.uint8)
    gate_up_codes = _block128_codes(gate_up_blocks)
    for half in range(2):  # gate rows, then up rows
        rows = torch.arange(half * inter + start, half * inter + start + size, device=device)
        w13[half * padded : half * padded + size] = gate_up_bytes[rows]
        s13[half * padded : half * padded + size] = gate_up_codes[rows // 128]
    w2 = torch.zeros((hidden, padded), dtype=torch.uint8, device=device)
    w2[:, :size] = down.weight.view(torch.uint8)[:, start : start + size]
    s2 = torch.full((hidden, padded // 32), 127, dtype=torch.uint8, device=device)
    rows = torch.arange(hidden, device=device)
    s2[:, : size // 32] = _block128_codes(down_blocks)[
        rows // 128, start // 32 : (start + size) // 32
    ]
    return w13.view(torch.float8_e4m3fn), s13, w2.view(torch.float8_e4m3fn), s2


def full_tp_shared_expert_forward(
    x: torch.Tensor,
    weights,
    swiglu_limit: Optional[float],
    *,
    use_sm103_fast_fc1: bool = False,
    use_sm103_fast_fc2: bool = False,
) -> torch.Tensor:
    """Compute one rank's unscaled contribution to the shared expert TP sum.

    Args:
        x: BF16 token rows.
        weights: Local gate/up and down weights with their linear scales.
        swiglu_limit: Optional SwiGLU clamp.
        use_sm103_fast_fc1: Enable the SM103 gate/up producer for up to eight rows.
        use_sm103_fast_fc2: Tune both projections together during warmup and reuse the selected tactic.
    """
    from ..modules.low_m_gemm import mxfp8_lowm_linear, swiglu_out_supported
    from ..modules.swiglu import swiglu

    w13, s13, w2, s2 = weights
    sm107_fusion = (
        get_sm_version() == 107
        and 0 < x.shape[0] <= 16
        and w13.shape == (640, 5120)
        and w2.shape == (5120, 320)
    )
    mma_options = (True, False) if sm107_fusion and x.shape[0] <= 8 else None
    if (is_blackwell_datacenter() or sm107_fusion) and swiglu_out_supported(
        x.shape[0], x.shape[1], w13, swiglu_limit
    ):
        if (
            (use_sm103_fast_fc1 or use_sm103_fast_fc2)
            and 1 <= x.shape[0] <= 8
            and swiglu_limit is not None
        ):
            from ..moe.kernels.blackwell.sm103_shared_expert import run_sm103_shared_expert

            result = run_sm103_shared_expert(
                x, weights, swiglu_limit, native_fc1=use_sm103_fast_fc1, tune_fc2=use_sm103_fast_fc2
            )
            if result is not None:
                return result
        # Dependents wait before reading hidden; SM107 lets their weight loads start earlier.
        hidden = mxfp8_lowm_linear(
            x,
            w13,
            s13,
            swiglu_out_limit=swiglu_limit,
            release_after_wait=not sm107_fusion,
            mma_options=mma_options,
        )
        return mxfp8_lowm_linear(hidden, w2, s2, mma_options=mma_options)
    gate_up = mxfp8_lowm_linear(x, w13, s13)
    return mxfp8_lowm_linear(swiglu(gate_up, swiglu_limit=swiglu_limit), w2, s2)


def fuse_megamoe_shared_experts(
    layers, *, required: Optional[dict[str, bool]] = None
) -> dict[str, bool]:
    """Decide shared-expert fusion per combine format before the Linear transforms.

    Layers sharing a launch bucket's workspace must use the same kernel throughout a CUDA graph.
    Different combine formats have separate workspaces. Pass the DSpark draft's earlier decisions
    as ``required`` to constrain only the corresponding formats. Return a mapping from each requested
    combine format to whether all its layers fused. Omit formats with no requests.
    """
    groups: dict[str, list] = {}
    for layer in layers:
        # Other backends' fused shared experts need routing this model does not do.
        mlp = getattr(layer, "mlp", None)
        if (
            getattr(mlp, "shared_experts", None) is not None
            and isinstance(getattr(mlp.experts, "backend", None), MegaMoECuteDsl)
            and mlp.experts.num_fused_shared_expert > 0
        ):
            groups.setdefault(mlp.experts.backend.combine_format, []).append(mlp)
    return {
        fmt: _fuse_megamoe_shared_expert_group(fmt, mlps, required.get(fmt) if required else None)
        for fmt, mlps in groups.items()
    }


def _fuse_megamoe_shared_expert_group(fmt: str, mlps, required: Optional[bool]) -> bool:
    unfusable = [
        mlp.experts.layer_idx
        for mlp in mlps
        if not mlp.experts.backend.can_fuse_shared_expert(mlp.shared_experts)
    ]
    if required and unfusable:
        raise ValueError(
            f"MegaMoE cannot fuse the shared experts of layers {unfusable} with {fmt} combine. "
            "Layers sharing their workspaces already fused their shared experts. "
            "Set moe_config.megamoe_fuse_shared_expert=False."
        )
    if required is False or unfusable:
        if unfusable:
            logger.warning(
                f"MegaMoE cannot fuse the shared experts of layers {unfusable}. "
                "Fusion requires a supported FP8 block-scale MLP. "
                f"All layers with {fmt} combine keep their shared experts separate."
            )
        for mlp in mlps:
            mlp.experts.backend.decline_shared_expert()
        return False
    for mlp in mlps:
        mlp.experts.fuse_shared_expert(mlp.shared_experts)
        mlp.shared_experts = None
    return True


class DeepseekV4MoE(nn.Module):
    # Set per instance in __init__; the default covers instances built without it.
    _per_layer_dynamic_eplb_enabled = False

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        shared_expert_intermediate_size: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        dtype: Optional[torch.dtype] = None,
        model_config: ModelConfig = ModelConfig(),
        override_quant_config: Optional[QuantConfig] = None,
        layer_idx: Optional[int] = None,
    ):
        from ..distributed import AllReduce

        super().__init__()
        config = model_config.pretrained_config
        self.top_k = top_k
        self.use_dp = model_config.mapping.enable_attention_dp
        self.gate = DeepseekV4Gate(
            hidden_size,
            num_experts,
            top_k=top_k,
            n_group=config.n_group,
            topk_group=config.topk_group,
            routed_scaling_factor=config.routed_scaling_factor,
            is_hashed=layer_idx < config.n_hash_layers,
            vocab_size=config.vocab_size,
            dtype=dtype,
            fuse_routing_kernel=True,
            apply_routing=False,
            moe_backend=model_config.moe_backend,
            has_vl_bias=bool(getattr(config, "use_vision_bias", False)),
            use_sm103_low_m=getattr(config, "model_type", None)
            in ("deepseek_v41", "deepseek_v41_text"),
            small_m_logit_partials=bool(
                model_config.extra_attrs.get("moe_router_partials_small_m", False)
            ),
        )
        experts_quant_config = self._get_experts_quant_config(model_config, layer_idx)
        if override_quant_config is not None and experts_quant_config is model_config.quant_config:
            experts_quant_config = override_quant_config

        # One uniform clamp for the whole layer; the selected backend's
        # ``activation_support`` decides whether its kernels take that as a
        # per-expert ``float32`` buffer or a baked scalar.
        swiglu_limit = getattr(config, "swiglu_limit", None)
        moe_activation = (
            SwigluActivation(clamp=float(swiglu_limit))
            if swiglu_limit is not None
            else DEFAULT_MOE_ACTIVATION
        )

        self.experts = create_moe(
            num_experts=num_experts,
            routing_method=self.gate.routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            reduce_results=False,  # In both low‑latency and attention‑DP modes, FusedMoE skips the in‑op all‑reduce.
            model_config=model_config,
            override_quant_config=experts_quant_config,
            aux_stream_dict=aux_stream_dict,
            layer_idx=layer_idx,
            # DS-R1 W4A8 is only supported through custom quantization script from
            # examples/quantization/quantize_mixed_precision_moe.py
            weight_loading_mode=(
                MoEWeightLoadingMode.W4A8_CUSTOM
                if experts_quant_config.layer_quant_mode.is_int4_weight_only_per_group()
                else MoEWeightLoadingMode.VANILLA
            ),
            activation=moe_activation,
        )

        self.mapping = model_config.mapping

        gate_up_quant_config, down_quant_config = self._get_shared_expert_projection_quant_configs(
            model_config, layer_idx
        )
        shared_model_config = model_config
        if (
            gate_up_quant_config == down_quant_config
            and gate_up_quant_config is not model_config.quant_config
        ):
            shared_model_config = model_config.copy_with(quant_config=gate_up_quant_config)

        quantized_block_sizes = [
            quant_config.group_size
            for quant_config in (gate_up_quant_config, down_quant_config)
            if (
                quant_config is not None
                and quant_config.quant_algo is not None
                and quant_config.group_size is not None
            )
        ]
        block_size = max(quantized_block_sizes, default=1)
        k32_shared = (
            down_quant_config is not None
            and down_quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            and down_quant_config.group_size == 32
        )
        # The down projection still quantizes activations in groups of 128.
        if k32_shared:
            block_size = max(block_size, 128)
        shared_tp_size, self.shared_output_scale = self._compute_shared_expert_tp_size(
            shared_expert_intermediate_size, block_size
        )
        # (piece, pieces) of this rank's shared-expert shard that its decode forwards run, and
        # their weights once built; the shard's tp_size // shared_tp_size replicas take one each.
        from ..moe.fused_moe.impl_contract import MoEDecodeOptions

        decode_options = MoEDecodeOptions.of(model_config.extra_attrs)
        self._sm103_fast_shared_fc1 = decode_options.sm103_fast_shared_fc1
        self._sm103_fast_shared_fc2 = (
            decode_options.sm103_fast_shared_fc2
            and not self._keep_stock_shared_fc2(model_config, experts_quant_config.quant_algo)
        )
        self._full_tp_shared_piece = None
        self._full_tp_shared_weights = None
        if self.shared_output_scale is not None:
            from ..modules.low_m_gemm import lowm_fp8_supported

            if lowm_fp8_supported():
                self._full_tp_shared_piece = (
                    self.mapping.tp_rank // shared_tp_size,
                    self.mapping.tp_size // shared_tp_size,
                )

        load_balancer_config = getattr(model_config, "moe_load_balancer", None)
        self._per_layer_dynamic_eplb_enabled = (
            getattr(load_balancer_config, "mode", None) == "per_layer_dynamic"
        )
        self._per_layer_dynamic_eplb_auxiliary_sms = (
            int(load_balancer_config.auxiliary_sms) if self._per_layer_dynamic_eplb_enabled else 0
        )
        rebalance_backend = getattr(self.experts, "backend", self.experts)
        # The fused shared FC1/activation/FC2 kernel comes with the routed MegaMoE
        # backend; ask that backend for the capability instead of naming a concrete
        # implementation here. Per-layer dynamic EPLB is not a condition, but the
        # kernel runs only without decode CUDA graphs, as that load balancer
        # requires; breakable prefill graphs (planner halo_r) capture it.
        use_fused_fc12 = (
            self._shared_fc12_backend_supported(rebalance_backend)
            and is_sm_100f()
            and self._shared_fc12_quantization_supported(gate_up_quant_config, down_quant_config)
            and not model_config.use_cuda_graph
        )

        shared_mlp_cls = GatedMLP
        if use_fused_fc12:
            from ..modules.megamoe_shared_mlp import MegaMoESharedMLP

            shared_mlp_cls = MegaMoESharedMLP

        # Only fused FC12 accepts an SM budget; other shared MLP backends stay unrestricted.
        shared_reserved_sms = (
            self._per_layer_dynamic_eplb_auxiliary_sms
            if use_fused_fc12 and self._per_layer_dynamic_eplb_enabled
            else 0
        )
        shared_mlp_kwargs = {"fc12_reserved_sms": shared_reserved_sms} if use_fused_fc12 else {}

        self.shared_experts = shared_mlp_cls(
            hidden_size=hidden_size,
            intermediate_size=shared_expert_intermediate_size,
            bias=False,
            dtype=dtype,
            config=shared_model_config,
            overridden_tp_size=shared_tp_size,
            reduce_output=False,
            # The CuTe DSL GEMM has no K32 kernel off SM107; there K32 shared experts run DeepGEMM.
            use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm
            and not (k32_shared and get_sm_version() != 107),
            swiglu_limit=swiglu_limit,
            **shared_mlp_kwargs,
        )

        self.allreduce = None
        if not self.use_dp and self.mapping.tp_size > 1:
            # The dtype lets AUTO route a multi-node TP group to MNNVL AllReduce;
            # without it the reduction always takes the NCCL path.
            self.allreduce = AllReduce(
                mapping=model_config.mapping,
                strategy=model_config.allreduce_strategy,
                dtype=config.torch_dtype,
            )
        self.aux_stream = aux_stream_dict[AuxStreamType.MoeShared]
        self.event_dict = {key: torch.cuda.Event() for key in [EventType.Main, EventType.MoeShared]}
        # Recorded by the routed path where a forked shared expert starts (_fork_after_routing).
        self._post_routing_event = torch.cuda.Event()
        self.eager_overlap_min_tokens: int | None = (
            _EAGER_SHARED_EXPERT_OVERLAP_MIN_TOKENS
            if self._eager_overlap_eligible(self.experts)
            else None
        )

        # Store config values for perfect routing.
        self.model_config = model_config
        self.dtype = dtype

    def _compute_shared_expert_tp_size(
        self, intermediate_size: int, block_size: int
    ) -> tuple[int, float | None]:
        """
        In the case of Deepseek-R1, the TP size of MLP is capped by intermediate_size // block_size.
        For example, when the intermediate_size is 2048 and block scaling size is 128,
        TP sizes are limited to {1, 2, 4, 8, 16} because of 2048/128 = 16.

        Args:
            intermediate_size (int): MLP intermediate size.
            block_size (int): The quantization block scale size. In the case of Deepseek FP8 recipe,
                it's 128. For NVFP4, it's 16.

        Returns:
            tuple[int, float | None]: A tuple containing (shared_tp_size, shared_output_scale).
                - shared_tp_size: The computed TP size.
                - shared_output_scale: The output scale factor, or None if not needed.
        """

        assert intermediate_size % block_size == 0, (
            "intermediate_size must be divisible by block_size."
        )

        shared_output_scale = None
        # The block scale size is 128, which requires shared_expert_intermediate_size to be divisible by 128.
        if self.use_dp:
            # If using attention DP, the shared experts also use DP instead of TP.
            shared_tp_size = 1
        else:
            # Due to the restriction of block scale size (i.e., 128), the supported
            # TP sizes only include 1, 2, 4, 8, and 16. The math.gcd operation ensures that
            # shared_tp_size falls in the supported TP sizes.
            shared_tp_size = math.gcd(
                intermediate_size // block_size,
                self.mapping.tp_size,
            )
            # If shared_tp_size has been overridden, the output of shared experts needs
            # to be scaled down accordingly before all-reduce.
            if shared_tp_size != self.mapping.tp_size:
                shared_output_scale = shared_tp_size / self.mapping.tp_size

        return shared_tp_size, shared_output_scale

    @staticmethod
    def _keep_stock_shared_fc2(model_config: ModelConfig, routed_quant: QuantAlgo | None) -> bool:
        # On GB300, the TP4/EP4 DSpark-5 graph with NVFP4 routed experts took longer
        # with pair tuning. Preserve the stock FC2 for that configuration only.
        mapping = model_config.mapping
        spec = model_config.spec_config
        return (
            routed_quant == QuantAlgo.NVFP4
            and mapping.tp_size == mapping.moe_ep_size == 4
            and not mapping.enable_attention_dp
            and spec is not None
            and spec.spec_dec_mode.is_dspark()
            and spec.max_draft_len == 5
        )

    @staticmethod
    def _eager_overlap_eligible(experts: MoE | VanillaMoE) -> bool:
        """Only layers with a communication strategy: dispatch and combine leave SMs idle."""
        return isinstance(experts, MoE) and experts.has_comm_strategy

    @staticmethod
    def _get_experts_quant_config(model_config, layer_idx: int) -> QuantConfig:
        if getattr(model_config, "quant_config_dict", None) is None:
            return model_config.quant_config
        experts_quant_config = layerwise_moe_quant_config(
            model_config.quant_config_dict, f"model.layers.{layer_idx}.mlp.experts"
        )
        if experts_quant_config is None:
            return model_config.quant_config
        return experts_quant_config

    @staticmethod
    def _get_shared_expert_projection_quant_configs(
        model_config, layer_idx: int
    ) -> tuple[Optional[QuantConfig], Optional[QuantConfig]]:
        base_name = f"model.layers.{layer_idx}.mlp.shared_experts"
        quant_config_dict = getattr(model_config, "quant_config_dict", None) or {}
        global_quant_config = model_config.quant_config

        gate_up_name = f"{base_name}.gate_up_proj"
        gate_name = f"{base_name}.gate_proj"
        up_name = f"{base_name}.up_proj"
        down_name = f"{base_name}.down_proj"

        # Match apply_layerwise_quant_config exactly for the actual fused
        # gate_up Linear: the first gate_proj/gate_up_proj entry wins, while an
        # up-only entry does not independently reconfigure a fused weight.
        gate_up_quant_config = global_quant_config
        for name, candidate in quant_config_dict.items():
            if gate_name in name or gate_up_name in name:
                gate_up_quant_config = candidate
                break
        down_quant_config = quant_config_dict.get(down_name, global_quant_config)

        # apply_quant_config_exclude_modules runs after layerwise overrides and
        # excludes the fused gate_up Linear when any fused constituent matches.
        if global_quant_config is not None:
            unquantized = QuantConfig(
                quant_algo=None,
                kv_cache_quant_algo=global_quant_config.kv_cache_quant_algo,
            )
            if any(
                global_quant_config.is_module_excluded_from_quantization(name)
                for name in (gate_up_name, gate_name, up_name)
            ):
                gate_up_quant_config = unquantized
            if global_quant_config.is_module_excluded_from_quantization(down_name):
                down_quant_config = unquantized
        return gate_up_quant_config, down_quant_config

    @staticmethod
    def _shared_fc12_backend_supported(backend) -> bool:
        capabilities = getattr(backend, "capabilities", None)
        return bool(getattr(capabilities, "supports_per_layer_dynamic_eplb", False))

    @staticmethod
    def _shared_fc12_quantization_supported(
        gate_up_quant_config: Optional[QuantConfig],
        down_quant_config: Optional[QuantConfig],
    ) -> bool:
        return (
            gate_up_quant_config is not None
            and gate_up_quant_config == down_quant_config
            and gate_up_quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            and gate_up_quant_config.group_size == 128
        )

    @torch.no_grad()
    def cache_derived_state(self) -> None:
        if self._full_tp_shared_weights is None or self._full_tp_shared_piece is None:
            return
        # Graphs retain the addresses of the decode piece across a refit.
        with torch.inference_mode(False):
            refreshed = full_tp_shared_expert_weights(
                self.shared_experts, *self._full_tp_shared_piece
            )
        if refreshed is None:
            raise ValueError("The refit changed the shared expert's decode layout")
        cached = self._full_tp_shared_weights
        if all(
            not old.is_inference()
            and old.shape == new.shape
            and old.dtype == new.dtype
            and old.device == new.device
            for old, new in zip(cached, refreshed)
        ):
            for old, new in zip(cached, refreshed):
                old.copy_(new)
        else:
            self._full_tp_shared_weights = refreshed

    def shared_output(
        self, hidden_states: torch.Tensor, fp8_1x128: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """The shared expert's output for ``hidden_states`` (``fp8_1x128``: its FP8 1x128 copy, which the FP8
        projection reads instead), scaled by ``shared_output_scale`` where the expert is a TP shard."""
        if hidden_states.shape[0] == 0:
            # Shared experts have no collectives and need no empty GEMMs.
            return torch.empty_like(hidden_states)
        weights = None if fp8_1x128 is not None else self._full_tp_shared(hidden_states)
        if weights is not None:
            return full_tp_shared_expert_forward(
                hidden_states,
                weights,
                self.shared_experts.swiglu_limit,
                use_sm103_fast_fc1=self._sm103_fast_shared_fc1,
                use_sm103_fast_fc2=self._sm103_fast_shared_fc2,
            )
        # The FP8 projection would quantize these same bytes itself.
        shared_output = self.shared_experts(fp8_1x128 if fp8_1x128 is not None else hidden_states)
        if self.shared_output_scale is not None:
            shared_output *= self.shared_output_scale
        return shared_output

    def _full_tp_shared(self, hidden_states: torch.Tensor):
        """This rank's shared-expert piece for a decode-sized BF16 input (``full_tp_shared_expert_
        weights``), built on its first use outside graph capture; None runs the replicated shard."""
        if (
            self._full_tp_shared_piece is None
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.dim() != 2
            or not 0 < hidden_states.shape[0] <= _SHARED_EXPERT_FULL_TP_MAX_ROWS
            or not hidden_states.is_contiguous()
            or hidden_states.data_ptr() % 16
        ):
            return None
        if self._full_tp_shared_weights is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            with torch.inference_mode(False):
                weights = full_tp_shared_expert_weights(
                    self.shared_experts, *self._full_tp_shared_piece
                )
            if weights is None:
                self._full_tp_shared_piece = None
                return None
            self._full_tp_shared_weights = weights
        return self._full_tp_shared_weights

    @torch.no_grad()
    def post_load_weights(self) -> None:
        """Refresh ``_full_tp_shared_weights`` in place after refit once ``shared_experts``
        has finished ``transform_weights()`` so captured decode CUDA graphs keep their addresses."""
        if (
            self._full_tp_shared_weights is None
            or self._full_tp_shared_piece is None
            or self.shared_experts is None
        ):
            return
        for proj in (self.shared_experts.gate_up_proj, self.shared_experts.down_proj):
            if hasattr(proj, "process_weights_after_loading"):
                proj.process_weights_after_loading()
            if hasattr(proj, "transform_weights"):
                proj.transform_weights()
        self.cache_derived_state()

    def compute_routed_output(
        self,
        hidden_states,
        hidden_states_fp4,
        input_ids,
        all_rank_num_tokens,
        do_finalize,
        image_mask: Optional[torch.Tensor] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
    ):
        # max-throughput
        use_dp_padding = False
        # Add DP padding on SM120 for context comm performance
        # TODO: Move this model-agonostic part to MoE
        if self.use_dp and self.mapping.tp_size > 1 and is_sm_120f():
            use_dp_padding = True
            hidden_states = torch.nn.functional.pad(
                hidden_states, (0, 0, 0, max(all_rank_num_tokens) - hidden_states.shape[0])
            )
            input_ids = torch.nn.functional.pad(
                input_ids,
                (0, max(all_rank_num_tokens) - input_ids.shape[0]),
                value=self.model_config.pretrained_config.pad_token_id,
            )
            if image_mask is not None:
                image_mask = torch.nn.functional.pad(
                    image_mask, (0, max(all_rank_num_tokens) - image_mask.shape[0]), value=False
                )
            if unrouted_rows is not None:
                unrouted_rows = torch.nn.functional.pad(
                    unrouted_rows, (0, 0, 0, max(all_rank_num_tokens) - unrouted_rows.shape[0])
                )

        takes_partials = getattr(self.experts, "routes_from_logit_partials", None)
        if (
            hidden_states_fp4 is None
            and takes_partials is not None
            and takes_partials(routing_aux=image_mask)
        ):
            router_logits = self.gate(
                hidden_states,
                partials=True,
                defer=moe_hooks is None or moe_hooks.post_routing is None,
            )
        else:
            router_logits = self.gate(hidden_states)
        if moe_hooks is not None and isinstance(
            getattr(self.experts, "scheduler", None), FusedCommMoEScheduler
        ):
            # The fused MoE launch also routes: a forked shared expert starts here, ahead of it.
            moe_hooks.run_post_routing()

        # When ENABLE_PERFECT_ROUTER=1, the FusedMoE backend swaps router_logits
        # for cached ideal logits inside its own forward (interface.py:
        # MoE.forward -> _maybe_get_perfect_router_logits), so we don't need to
        # do the substitution here. Replacing router_logits in this wrapper
        # would duplicate the work and use the wrong ep_rank/routing_method.

        routed_output = self.experts(
            hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states,
            router_logits,
            input_ids=input_ids,
            do_finalize=do_finalize,
            output_dtype=hidden_states.dtype,
            all_rank_num_tokens=all_rank_num_tokens,
            use_dp_padding=use_dp_padding,
            routing_aux=image_mask,
            **({"moe_hooks": moe_hooks} if moe_hooks is not None else {}),
            **({"unrouted_rows": unrouted_rows} if unrouted_rows is not None else {}),
        )

        return routed_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        hidden_states_fp4: Optional[Fp4QuantizedTensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        all_rank_num_tokens: Optional[list[int]] = None,
        final_all_reduce_params: Optional[AllReduceParams] = None,
        do_finalize: Optional[bool] = True,
        image_mask: Optional[torch.Tensor] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        defer_moe_fold: bool | Literal["engram_fp4", "shared_add"] = False,
    ) -> Any:
        """``unrouted_rows`` (bool ``[rows, 1]``) marks filler rows the routed experts may skip.
        ``defer_moe_fold`` lets a downstream split mHC boundary fold either an unreduced BF16
        MegaMoE combine plane (:class:`MoeCombinePlane`) or ``shared + routed``
        (:class:`MoeSharedAdd`) directly into its post-update launch. The Engram consumer
        can also fold existing E2M1 rows with BF16 maxima. ``"shared_add"`` asks for the pair
        only: the backend keeps its own top-k reduce."""
        if not do_finalize:
            assert not self.use_dp

        fold_eligible = bool(
            defer_moe_fold
            and do_finalize
            and (self.use_dp or self.mapping.tp_size == 1)
            and hidden_states.shape[0] > 0
        )
        backend = getattr(self.experts, "backend", None)
        max_chunk_tokens = (
            max(all_rank_num_tokens) if all_rank_num_tokens else int(hidden_states.shape[0])
        )
        packed_engram = defer_moe_fold == "engram_fp4"
        if packed_engram:
            fold_eligible = (
                fold_eligible
                and self.shared_experts is not None
                and self.top_k == 6
                and hasattr(backend, "supports_engram_fp4_fold")
                and backend.supports_engram_fp4_fold(max_chunk_tokens)
            )
        defer_backend = (
            backend
            if (
                fold_eligible
                and defer_moe_fold != "shared_add"
                and backend is not None
                and hasattr(backend, "supports_deferred_bf16_topk_reduce")
                and (packed_engram or backend.supports_deferred_bf16_topk_reduce(max_chunk_tokens))
            )
            else None
        )

        if self.shared_experts is None:
            # The routed experts' fused kernel also ran the shared expert and added its output.
            if not do_finalize:
                raise ValueError("A fused shared expert requires do_finalize.")
            if defer_backend is not None:
                with defer_backend.defer_bf16_topk_reduce() as slot:
                    final_hidden_states = self.compute_routed_output(
                        hidden_states,
                        hidden_states_fp4,
                        input_ids,
                        all_rank_num_tokens,
                        do_finalize,
                        image_mask=image_mask,
                        unrouted_rows=unrouted_rows,
                    )
                unreduced_fused = slot[0]
                if unreduced_fused is not None:
                    from ..modules.mhc.mhc_lowm import MoeCombinePlane

                    if unreduced_fused.shared_output is not None:
                        return MoeCombinePlane(
                            shared=unreduced_fused.shared_output,
                            combine_plane=unreduced_fused.combine_plane,
                            topk_idx=unreduced_fused.topk_idx,
                            num_experts=unreduced_fused.num_experts,
                            topk_score=unreduced_fused.topk_score,
                            single_round=True,
                            is_live=unreduced_fused.is_live,
                            shared_live_row_word=unreduced_fused.shared_live_row_word,
                            shared_live_rows=unreduced_fused.shared_live_rows,
                        )
                    final_hidden_states = MoeCombinePlane(
                        shared=torch.zeros_like(final_hidden_states),
                        combine_plane=unreduced_fused.combine_plane,
                        topk_idx=unreduced_fused.topk_idx,
                        num_experts=unreduced_fused.num_experts,
                        topk_score=unreduced_fused.topk_score,
                        single_round=True,
                        is_live=unreduced_fused.is_live,
                    ).finalize()
            else:
                final_hidden_states = self.compute_routed_output(
                    hidden_states,
                    hidden_states_fp4,
                    input_ids,
                    all_rank_num_tokens,
                    do_finalize,
                    image_mask=image_mask,
                    unrouted_rows=unrouted_rows,
                )
            if not self.use_dp and self.mapping.tp_size > 1:
                final_hidden_states = self.allreduce(
                    final_hidden_states, all_reduce_params=final_all_reduce_params
                )
            return final_hidden_states

        unreduced_plane: list[Any] = [None]

        def _compute_shared_output():
            # Fp4QuantizedTensor declares fp8_1x128 (None unless its producer wrote the FP8 1x128 copy)
            fp8_1x128 = None if hidden_states_fp4 is None else hidden_states_fp4.fp8_1x128
            return self.shared_output(hidden_states, fp8_1x128)

        def _compute_routed_output(moe_hooks=None):
            if defer_backend is not None:
                with defer_backend.defer_bf16_topk_reduce() as slot:
                    routed_output = self.compute_routed_output(
                        hidden_states,
                        hidden_states_fp4,
                        input_ids,
                        all_rank_num_tokens,
                        do_finalize,
                        image_mask=image_mask,
                        moe_hooks=moe_hooks,
                        unrouted_rows=unrouted_rows,
                    )
                unreduced_plane[0] = slot[0]
            else:
                routed_output = self.compute_routed_output(
                    hidden_states,
                    hidden_states_fp4,
                    input_ids,
                    all_rank_num_tokens,
                    do_finalize,
                    image_mask=image_mask,
                    moe_hooks=moe_hooks,
                    unrouted_rows=unrouted_rows,
                )
            return routed_output

        # NOTE: define compiled helpers at module scope to avoid defining decorators inside compiled frames

        def _add_shared_output(routed_output: torch.Tensor, shared_output: torch.Tensor) -> Any:
            # When called from maybe_execute_in_parallel_and_combine (not fold_eligible), must
            # return a new tensor: the shared output may be in the aux stream's pool.
            if routed_output.dim() == 3:
                assert shared_output.numel() * self.top_k == routed_output.numel(), (
                    "unmatched tensor shape"
                )
                return moe_reduce_add_shared_output(routed_output, shared_output)
            assert shared_output.size() == routed_output.size(), "unmatched tensor shape"
            if unreduced_plane[0] is not None:
                from ..modules.mhc.mhc_lowm import MoeCombinePlane

                u = unreduced_plane[0]
                if (u.fp4_scales is not None) != packed_engram:
                    raise RuntimeError("MegaMoE returned a different combine format than requested")
                return MoeCombinePlane(
                    shared=shared_output,
                    combine_plane=u.combine_plane,
                    fp4_scales=u.fp4_scales,
                    topk_idx=u.topk_idx,
                    num_experts=u.num_experts,
                    topk_score=u.topk_score,
                    single_round=False,
                    is_live=u.is_live,
                )
            if (
                fold_eligible
                and routed_output.dim() == 2
                and routed_output.dtype == torch.bfloat16
                and shared_output.dtype == torch.bfloat16
            ):
                from ..modules.mhc.mhc_lowm import MoeSharedAdd

                return MoeSharedAdd(shared=shared_output, routed=routed_output)
            return shared_output + routed_output

        # With per-layer dynamic EPLB, the route runs the shared experts after
        # MAIN has enqueued the replica planner and its copy on the high-priority
        # copy stream, so they overlap planning and the helper-weight copy.
        # Every rank installs the same function.
        if (
            self._per_layer_dynamic_eplb_enabled
            and self.shared_experts is not None
            and not do_multi_stream()
        ):
            _shared_box = {}

            def _overlap_shared():
                # Shared-expert scaling must run at most once per forward.
                if "out" not in _shared_box:
                    _shared_box["out"] = _compute_shared_output()

            with self.experts.load_balancer_overlap(_overlap_shared):
                routed_output = _compute_routed_output()
            # Compute shared experts here if the routed path did not run them.
            if "out" not in _shared_box:
                _shared_box["out"] = _compute_shared_output()
            shared_output = _shared_box["out"]
            if not do_finalize:
                return [shared_output, *routed_output]
            final_hidden_states = _add_shared_output(routed_output, shared_output)
            if not self.use_dp and self.mapping.tp_size > 1:
                final_hidden_states = self.allreduce(
                    final_hidden_states, all_reduce_params=final_all_reduce_params
                )
            return final_hidden_states

        if not do_finalize:
            routed_output, shared_output = maybe_execute_in_parallel(
                _compute_routed_output,
                _compute_shared_output,
                self.event_dict[EventType.Main],
                self.event_dict[EventType.MoeShared],
                self.aux_stream,
            )
            return [shared_output, *routed_output]
        else:
            fork_in_eager = (
                self.eager_overlap_min_tokens is not None
                and hidden_states.shape[0] >= self.eager_overlap_min_tokens
            )
            comm = getattr(self.experts, "comm", None)
            if (
                self.use_dp
                and hidden_states.shape[0] > 0
                and all_rank_num_tokens is not None
                and getattr(comm, "pull_combine_applies", lambda _: False)(max(all_rank_num_tokens))
            ):
                return self._forward_shared_into_combine(
                    _compute_routed_output,
                    _compute_shared_output,
                    _add_shared_output,
                    self.aux_stream is not None and forks_now(fork_in_eager),
                )
            routed_fn, shared_fn = _compute_routed_output, _compute_shared_output
            will_fork = (
                self.aux_stream is not None
                and not torch.compiler.is_compiling()
                and (do_multi_stream() if fold_eligible else forks_now(fork_in_eager))
            )
            if will_fork:
                routed_fn, shared_fn = self._fork_after_routing(routed_fn, shared_fn)
            if fold_eligible:
                # Deferred wrappers return shared_output directly for the downstream mHC boundary
                # to consume, so use maybe_execute_in_parallel() (which records shared_output on
                # the calling stream outside capture/compile and omits the eager aux-stream wait).
                routed_output, shared_output = maybe_execute_in_parallel(
                    routed_fn,
                    shared_fn,
                    self.event_dict[EventType.Main],
                    self.event_dict[EventType.MoeShared],
                    self.aux_stream,
                )
                final_hidden_states = _add_shared_output(routed_output, shared_output)
            else:
                final_hidden_states = maybe_execute_in_parallel_and_combine(
                    routed_fn,
                    shared_fn,
                    _add_shared_output,
                    self.event_dict[EventType.Main],
                    self.event_dict[EventType.MoeShared],
                    self.aux_stream,
                    fork_in_eager=fork_in_eager,
                )

            if not self.use_dp and self.mapping.tp_size > 1:
                final_hidden_states = self.allreduce(
                    final_hidden_states, all_reduce_params=final_all_reduce_params
                )

            return final_hidden_states

    def _fork_after_routing(self, routed, shared):
        """Wrap the routed and shared paths of a forking forward so that the shared expert, on the
        aux stream, starts right after the routed path's routing (or its router gate, ahead of a
        fused MoE launch that routes) instead of at the MoE entry: its first GEMM, which occupies
        every SM, no longer stretches the routing kernels. Without that point it starts at entry."""
        event = self._post_routing_event
        recorded = []

        def record():
            event.record()
            recorded.append(True)

        def routed_from_entry():
            return routed(MoEForwardHooks(post_routing=record))

        def shared_after_routing():
            if recorded:
                torch.cuda.current_stream().wait_event(event)
            return shared()

        return routed_from_entry, shared_after_routing

    def _forward_shared_into_combine(self, routed, shared, add, fork: bool) -> torch.Tensor:
        """Let the routed path's combine add the shared expert's output; if the combine does not
        take it, add it after. A forking shared expert is issued onto the aux stream right after
        the routed path's routing (see ``_fork_after_routing``), else it runs first."""
        main = torch.cuda.current_stream()
        hooks = MoEForwardHooks()
        issued = []

        def issue():
            ready = None
            if fork:
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    output = shared()
                    self.event_dict[EventType.MoeShared].record()
                ready = self.event_dict[EventType.MoeShared]
            else:
                output = shared()
            issued.append((output, ready))
            hooks.addend, hooks.addend_ready = output, ready

        if fork:
            hooks.post_routing = issue
        else:
            issue()
        routed_output = routed(hooks)
        if not issued:
            # The routed path has no routing point: the shared expert runs after it.
            issue()
        shared_output, ready = issued[0]
        if ready is not None:
            main.wait_event(ready)
            if not torch.cuda.is_current_stream_capturing():
                # Allocated on the aux stream, last read on this one.
                shared_output.record_stream(main)
        return routed_output if hooks.addend_fused else add(routed_output, shared_output)


class DeepseekV4DecoderLayer(DecoderLayer):
    # Subclass hook: the attention implementation this layer instantiates.
    attention_cls = DeepseekV4Attention

    def _make_engram(self, layer_idx: int, engram_config, vocab_sizes_flat, stream) -> Engram:
        """Build this layer's Engram module.

        A hook because V4.1's Engram differs in construction, not just in
        ``forward``: it has no depthwise convolution and its n-gram table is
        row-sharded, so it needs the mapping (see ``modeling_deepseekv41``).
        """
        return Engram(
            layer_id=layer_idx,
            config=engram_config,
            vocab_sizes_flat=vocab_sizes_flat,
            stream=stream,
        )

    def _make_mhc(self) -> mHC:
        """Build one mHC mixer for this layer.

        V4 pins the numerics it was tuned with -- ``post_mult_value=2.0`` and the
        module-default ``norm_eps``/``eps``. Subclasses whose checkpoint declares
        different mHC constants override this (see ``modeling_deepseekv41``).
        """
        config = self.config
        return mHC(
            config.hc_mult,
            config.hidden_size,
            config.hc_sinkhorn_iters,
            dtype=torch.float32,
            post_mult_value=2.0,
        )

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        attention_layer_idx: Optional[int] = None,
        mapping_with_cp: Optional[Mapping] = None,
        disable_post_moe_fusion: bool = False,
    ):
        super().__init__()
        self.model_config = model_config
        self.config = model_config.pretrained_config
        config = self.config

        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.num_experts = config.n_routed_experts
        self.num_shared_experts = config.n_shared_experts
        self.top_k = config.num_experts_per_tok

        self.mapping = model_config.mapping
        mapping = self.mapping
        self.enable_attention_dp = mapping.enable_attention_dp
        self.mlp_tp_size = mapping.tp_size
        self.is_p2p_supported = can_access_peer(mapping)

        self.hc_attn = self._make_mhc()

        if attention_layer_idx is None:
            attention_layer_idx = layer_idx

        self.self_attn = self.attention_cls(
            model_config,
            layer_idx=attention_layer_idx,
            aux_stream_dict=aux_stream_dict,
            reduce_output=not self.enable_attention_dp and self.mapping.tp_size > 1,
        )

        self.fusion_config = EagerFusionConfig()

        self.hc_ffn = self._make_mhc()

        # FIXME: incompatible with mixed quantization mode
        quant_config = self._get_decoder_layer_quant_config(model_config, layer_idx)
        self.is_nvfp4 = quant_config.layer_quant_mode.has_nvfp4()
        assert quant_config.quant_algo is not QuantAlgo.MIXED_PRECISION, (
            "MIXED_PRECISION is ambiguous"
        )

        self.allreduce = None
        self.moe_allreduce = None
        if not self.enable_attention_dp and self.mapping.tp_size > 1:
            self.allreduce = AllReduce(
                mapping=model_config.mapping,
                strategy=model_config.allreduce_strategy,
                dtype=config.torch_dtype,
            )
            self.moe_allreduce = MoEAllReduce(self.mapping)

        # The attention output projection (o_b_proj) completes the TP reduction
        # itself, so the tensor mHC hands to the MoE block is already replicated
        # across TP ranks. A pre-MoE all-reduce would only scale it by tp_size
        # ahead of an RMSNorm that cancels the scale, so none is issued.
        self.fusion_config.PRE_MOE_FUSION = False
        # DeepSeek-V4 applies the next RMSNorm after mHC post_mapping and the
        # next layer's mHC pre_mapping. Fusing the post-MoE all-reduce with the
        # next RMSNorm would normalize the raw MoE output before mHC post_mapping,
        # which is not equivalent.
        self.fusion_config.POST_MOE_FUSION = False

        self.mlp = DeepseekV4MoE(
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.moe_intermediate_size * self.num_shared_experts,
            dtype=config.torch_dtype,
            model_config=model_config,
            override_quant_config=quant_config,
            aux_stream_dict=aux_stream_dict,
            layer_idx=layer_idx,
        )

        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

        # When enable_attention_dp is True, we normally skip attention all-reduce since each
        # DP rank works on different batch elements. However, with CP > 1, attention is split
        # across CP ranks for the SAME batch element, so all-reduce is still needed.
        has_cp = mapping_with_cp is not None and mapping_with_cp.cp_size > 1
        can_skip_for_attention_dp = self.enable_attention_dp and not has_cp
        self.disable_attn_allreduce = (
            self.fusion_config.PRE_MOE_FUSION
            or self.fusion_config.PRE_MLP_FUSION
            or self.mapping.tp_size == 1
            or can_skip_for_attention_dp
        )

        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.layer_idx = layer_idx
        # is_first_layer is baked in at __init__ time so the Python-side branch in
        # forward() resolves at CUDA-graph capture time.
        self.is_first_layer = layer_idx == 0
        # fused_hc knob: pretrained-config attr `enable_fused_hc` controls whether
        # the MHC boundary fusion (`mHC.fused_hc`) is used. When False, fall back
        # to the unfused `post_mapping → pre_mapping` chain (same path engram
        # layers already take). Env var TRTLLM_MHC_ENABLE_FUSED_HC overrides the
        # config attr (set to "0" to force-disable for validation/rollback).
        self.enable_fused_hc = _resolve_enable_fused_hc(config)
        self.next_layer_layernorm: RMSNorm = None
        # Finalized in DeepseekV4ForCausalLM.post_load_weights once the full layer
        # list is visible: a layer may defer its hc_ffn.post_mapping only if
        # the next layer is able to absorb it via fused_hc (i.e. the next
        # layer has fused_hc enabled and no engram at its entry). Last layer
        # never defers — hc_head consumes the residual directly.
        self.defer_post_mapping: bool = False

        # Engram module (optional, for n-gram context augmentation)
        self.engram: Optional[Engram] = None
        _engram_config = getattr(config, "engram_config", None)
        _engram_vocab_sizes_by_layer = getattr(config, "engram_vocab_sizes_by_layer", {})
        if _engram_config is not None and layer_idx in _engram_vocab_sizes_by_layer:
            engram_stream = aux_stream_dict[AuxStreamType.EngramPrecompute]
            self.engram = self._make_engram(
                layer_idx,
                _engram_config,
                _engram_vocab_sizes_by_layer[layer_idx],
                engram_stream,
            )

    def _get_decoder_layer_quant_config(
        self, model_config: ModelConfig[PretrainedConfig], layer_idx: int
    ):
        """
        The MTP layer in the nvfp4 checkpoint is unquantized. Because the TRTLLM
        moe_backend only supports fp8/fp4 quantization, we need to override
        the quant_config for the MTP layer.
        """
        quant_config = model_config.quant_config

        layer_name = f"model.layers.{layer_idx}"
        if quant_config.is_module_excluded_from_quantization(layer_name):
            return QuantConfig(
                quant_algo=None,
                kv_cache_quant_algo=quant_config.kv_cache_quant_algo,
            )
        else:
            return model_config.quant_config

    def _compute_mlp_tp_size(self, intermediate_size: int, block_size: int) -> int:
        """
        For DeepSeek‑R1, MLP TP size is limited by intermediate_size // block_size
        and must also be multiples of gpus_per_node to avoid expensive inter‑node allreduce.

        Args:
            intermediate_size (int): MLP intermediate size.
            block_size (int): The quantization block scale size. In the case of Deepseek FP8 recipe,
                it's 128. For NVFP4, it's 16.

        Returns:
            int: The computed tp_size.
        """

        assert intermediate_size % block_size == 0, (
            "intermediate_size must be divisible by block_size."
        )
        if self.enable_attention_dp:
            # If using attention DP, the MLP also uses DP instead of TP.
            mlp_tp_size = 1
        else:
            # The two math.gcd operations ensure that mlp_tp_size falls in the candidate TP sizes.
            tp = math.gcd(
                intermediate_size // block_size,
                self.mapping.tp_size,
            )

            if tp > self.mapping.gpus_per_node:
                mlp_tp_size = math.gcd(
                    tp,
                    self.mapping.gpus_per_node,
                )  # Avoid costly inter-node TP
            else:
                mlp_tp_size = tp
        return mlp_tp_size

    def forward(
        self,
        position_ids: torch.IntTensor,
        hc_state,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
        input_ids: Optional[torch.IntTensor] = None,
        engram_embeddings=None,
        **kwargs,
    ):
        """mHC-aware decoder layer with boundary fusion.

        ``hc_state`` carries the mHC pipeline state across layers:

        - ``is_first_layer=True``: ``hc_state`` is the initial residual tensor
          ``[B, HC_MULT, hidden]`` (bf16). This layer bootstraps the stream
          with ``hc_attn.pre_mapping`` (aka the standalone ``hc_pre``).
        - ``is_first_layer=False``: ``hc_state`` is an ``HCState``. If
          ``is_deferred`` (fused path), the 4 tensors feed the current
          ``hc_attn.fused_hc``. Otherwise ``residual`` is already post-mapped
          by the prior layer and this layer just runs ``pre_mapping``.

        Returns an ``HCState``. Fused mode returns a deferred state carrying
        this layer's ``hc_ffn`` inputs, so the next layer absorbs
        ``hc_ffn.post_mapping`` via its own ``fused_hc``. Engram / unfused
        mode resolves the post_mapping in-layer and returns a resolved state.

        Engram (when enabled on this layer) injects a residual modification
        between the previous block's post_mapping and this block's pre_mapping.
        That mutation breaks the algebraic assumptions of ``fused_hc``, so
        engram-enabled layers fall back to the unfused
        ``post_mapping → +engram → pre_mapping`` chain at the entry boundary.
        The mid-layer ``attn → MoE`` boundary is always safe to fuse.
        """
        has_engram = self.engram is not None and engram_embeddings is not None

        # -------------------------------------------------------------------
        # Entry boundary: hc_pre (layer 0) or fused_hc / unfused chain.
        # _entry_boundary returns layer_input already normalized by
        # input_layernorm — fused via fused_hc on the deferred path, applied
        # as a standalone RMSNorm on the layer-0 / engram / non-deferred path.
        # -------------------------------------------------------------------
        residual, post_mix, comb_mix, layer_input = self._entry_boundary(
            hc_state, engram_embeddings, has_engram
        )

        # -------------------------------------------------------------------
        # Attention block (layer_input is already input_layernorm-normed)
        # -------------------------------------------------------------------
        x_attn = self.self_attn(
            position_ids=position_ids,
            hidden_states=layer_input,
            attn_metadata=attn_metadata,
            all_reduce_params=AllReduceParams(enable_allreduce=not (self.disable_attn_allreduce)),
            **kwargs,
        )

        # -------------------------------------------------------------------
        # Mid-layer boundary: fuse hc_attn.post_mapping + hc_ffn.pre_mapping.
        # No engram concern here because engram only fires at layer entry.
        # When enable_fused_hc=False, fall back to the unfused chain.
        # -------------------------------------------------------------------
        capture_this_layer = spec_metadata is not None and spec_metadata.is_layer_capture(
            self.layer_idx
        )
        is_dspark_capture = capture_this_layer and spec_metadata.spec_dec_mode.is_dspark()
        if capture_this_layer:
            self.fusion_config.POST_MOE_FUSION = False
        if is_dspark_capture:
            # DSpark captures the FULL post-mapped mHC residual stream (reference
            # `h.mean(dim=2)`), which is only materialized after
            # hc_ffn.post_mapping -- so post_mapping must resolve in-layer rather
            # than being deferred into the next layer's fused_hc.
            self.defer_post_mapping = False
        if self.enable_fused_hc:
            residual, post_mix, comb_mix, layer_input = self.hc_ffn.fused_hc(
                x_prev=x_attn,
                residual_prev=residual,
                post_mix_prev=post_mix,
                comb_mix_prev=comb_mix,
            )
        else:
            # Break fused_hc into post_mapping and pre_mapping as separate ops.
            residual = self.hc_attn.post_mapping(
                x=x_attn,
                residual=residual,
                post_layer_mix=post_mix,
                comb_res_mix=comb_mix,
            )
            post_mix, comb_mix, layer_input = self.hc_ffn.pre_mapping(residual)

        # -------------------------------------------------------------------
        # MoE block — returns x_ffn (post-MoE, already normed by
        # next_layer_layernorm when POST_MOE_FUSION is on).
        # -------------------------------------------------------------------
        x_ffn = self.forward_MoE(
            hidden_states=layer_input,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            input_ids=input_ids,
        )

        # Defer this layer's hc_ffn.post_mapping only when the NEXT layer can
        # absorb it via fused_hc (see post_load_weights). Otherwise resolve it
        # here and hand the next layer a fully post-mapped residual.
        if self.defer_post_mapping:
            return HCState.deferred(
                residual=residual, post_mix=post_mix, comb_mix=comb_mix, x_prev=x_ffn
            )
        resolved_residual = self.hc_ffn.post_mapping(
            x=x_ffn,
            residual=residual,
            post_layer_mix=post_mix,
            comb_res_mix=comb_mix,
        )
        if is_dspark_capture:
            # Capture the full mHC residual stream [N, hc_mult*hidden]; the DSpark
            # metadata means over the hc streams (reference `h.mean(dim=2)`) to
            # form the draft's captured context (``main_x``). This is the correct
            # representation -- NOT the pre-post_mapping MoE delta that the generic
            # capture in forward_MoE records for other spec modes.
            spec_metadata.maybe_capture_hidden_states(
                self.layer_idx,
                resolved_residual.reshape(resolved_residual.shape[0], -1),
                None,
            )
        return HCState.resolved(resolved_residual)

    def _entry_boundary(self, hc_state, engram_embeddings, has_engram):
        """Resolve the per-layer entry into (residual, post_mix, comb_mix, layer_input).

        Two code paths:
          1. fused: previous layer deferred its post_mapping; fold it into this
             layer's pre_mapping via hc_attn.fused_hc. The prev layer only
             defers when post_load_weights has proved we can absorb it here
             (no engram, fused_hc enabled), so a deferred state at entry is
             guaranteed fusable.
          2. unfused: previous layer already resolved its post_mapping (or
             this is layer 0); run pre_mapping on the residual directly.
        """
        # Fused entry: prev layer deferred its post_mapping; fold it into
        # hc_attn.fused_hc. By construction (post_load_weights), a deferred
        # state at entry is guaranteed fusable. Layer 0 receives the raw
        # residual tensor and has no HCState, so short-circuit on it.
        # input_layernorm is folded into fused_hc's layer_input epilogue, so
        # the returned layer_input is already RMSNorm-normalized.
        if not self.is_first_layer and hc_state.is_deferred:
            return self.hc_attn.fused_hc(
                x_prev=hc_state.x_prev,
                residual_prev=hc_state.residual,
                post_mix_prev=hc_state.post_mix,
                comb_mix_prev=hc_state.comb_mix,
                norm_weight=self.input_layernorm.weight,
                norm_eps=self.input_layernorm.variance_epsilon,
            )

        # Unfused entry: layer 0 hands us the initial residual tensor
        # [B, HC_MULT, hidden] directly; post-layer-0 hands us a resolved
        # HCState. Both collapse to "apply engram delta (if any) then run
        # pre_mapping". Apply input_layernorm here so the caller always sees
        # a normed layer_input regardless of which entry path ran.
        residual = hc_state if self.is_first_layer else hc_state.residual
        if has_engram:
            residual = residual + self.engram(residual, engram_embeddings)
        post_mix, comb_mix, layer_input = self.hc_attn.pre_mapping(residual)
        layer_input = self.input_layernorm(layer_input)
        return residual, post_mix, comb_mix, layer_input

    def forward_MoE(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
        input_ids: Optional[torch.IntTensor] = None,
        *,
        hidden_states_normalized: bool = False,
        image_mask: Optional[torch.Tensor] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        skip_allreduce: bool = False,
        trigger_allreduce_at_end: bool = True,
        unfinalized: bool = False,
        defer_moe_fold: bool | Literal["engram_fp4"] = False,
    ) -> Any:
        """``skip_allreduce`` / ``unfinalized``: the next mHC boundary all-reduces the partial
        output, or also combines the un-finalized expert rows, itself. ``defer_moe_fold`` lets
        the next split mHC boundary fold an unreduced BF16 combine plane or ``shared + routed``.
        Only ``"engram_fp4"`` accepts packed E2M1 rows with BF16 block maxima."""
        if hidden_states_normalized and self.fusion_config.PRE_MOE_FUSION:
            raise ValueError("Pre-normalized MoE input cannot use pre-MoE allreduce fusion")
        # A normalized input may also come quantized for the routed experts.
        hidden_states_fp4 = None
        if isinstance(hidden_states, Fp4QuantizedTensor):
            hidden_states_fp4 = hidden_states
            hidden_states = hidden_states.unquantized_hidden_states

        def _run_MoE(hidden_states, hidden_states_fp4, do_finalize, input_ids):
            return self.mlp(
                hidden_states,
                hidden_states_fp4,
                all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
                final_all_reduce_params=AllReduceParams(
                    enable_allreduce=not (
                        self.fusion_config.POST_MOE_FUSION
                        or self.mapping.tp_size == 1
                        or skip_allreduce
                    ),
                    # A consumer that prefetches before its PDL wait may launch early.
                    trigger_completion_at_end=trigger_allreduce_at_end,
                ),
                do_finalize=do_finalize,
                input_ids=input_ids,
                image_mask=image_mask,
                unrouted_rows=unrouted_rows,
                **(
                    {"defer_moe_fold": defer_moe_fold}
                    if defer_moe_fold and not self.fusion_config.POST_MOE_FUSION
                    else {}
                ),
            )

        if self.fusion_config.PRE_MOE_FUSION:
            # In DeepSeek-V4 the external residual connection is handled by mHC
            # (hc_ffn.post_mapping), so there is no residual to add here.
            # Use fused allreduce + RMSNorm (no residual addition).
            hidden_states = self.allreduce(
                hidden_states,
                all_reduce_params=AllReduceParams(
                    fusion_op=AllReduceFusionOp.RMS_NORM,
                    norm_weight=self.post_attention_layernorm.weight,
                    eps=self.post_attention_layernorm.variance_epsilon,
                    trigger_completion_at_end=False,
                ),
            )
        elif not hidden_states_normalized:
            # No fusion: just normalize.
            hidden_states = self.post_attention_layernorm(hidden_states)

        # Note: this fusion pattern is only supported for single-node TRTLLM-nvfp4 backend now
        do_finalize = self.mapping.is_multi_node() or (
            not (
                self.fusion_config.POST_MOE_FUSION
                and hidden_states.shape[0] <= self.moe_allreduce.max_token
                and self.model_config.moe_backend == "TRTLLM"
                and self.mlp.experts.has_nvfp4
                and self.is_p2p_supported
            )
        )

        if unfinalized:
            do_finalize = False
        hidden_states = _run_MoE(
            hidden_states,
            hidden_states_fp4=hidden_states_fp4,
            input_ids=input_ids,
            do_finalize=do_finalize,
        )

        if self.fusion_config.POST_MOE_FUSION:
            if do_finalize:
                # Fused allreduce + RMSNorm, no residual needed (mHC handles it).
                hidden_states = self.allreduce(
                    hidden_states,
                    all_reduce_params=AllReduceParams(
                        fusion_op=AllReduceFusionOp.RMS_NORM,
                        norm_weight=self.next_layer_layernorm.weight,
                        eps=self.next_layer_layernorm.variance_epsilon,
                        trigger_completion_at_end=False,
                    ),
                )
            else:
                assert len(hidden_states) == 4, "hidden_states must have 4 elements"

                shared_output = hidden_states[0]
                fc2_output = hidden_states[1]
                expert_scale_factor = hidden_states[2]
                expanded_idx_to_permuted_idx = hidden_states[3]

                moe_all_reduce_params = MoEAllReduceParams(
                    expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                    expert_scale_factor=expert_scale_factor,
                    shared_expert_output=shared_output,
                    residual=None,
                    norm_weight=self.next_layer_layernorm.weight,
                    eps=self.next_layer_layernorm.variance_epsilon,
                    is_cutlass_min_latency=False,
                )
                (hidden_states,) = self.moe_allreduce(
                    fc2_output, all_reduce_params=moe_all_reduce_params
                )
        else:
            # DSpark captures the post-mapped mHC residual stream after this layer
            # (done in the decoder-layer forward), not the pre-post_mapping MoE
            # output recorded here for other spec modes.
            if (
                spec_metadata is not None
                and spec_metadata.is_layer_capture(self.layer_idx)
                and not spec_metadata.spec_dec_mode.is_dspark()
            ):
                spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states, None)

        return hidden_states


class DeepseekV4MTP(DeepseekV4DecoderLayer):
    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        attention_layer_idx: Optional[int] = None,
    ):
        super().__init__(
            model_config,
            layer_idx,
            aux_stream_dict,
            attention_layer_idx=attention_layer_idx,
            disable_post_moe_fusion=True,
        )
        config = model_config.pretrained_config
        self.hidden_dim = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.num_experts = config.n_routed_experts
        self.num_shared_experts = config.n_shared_experts
        self.top_k = config.num_experts_per_tok

        self.aux_stream = aux_stream_dict[AuxStreamType.MoeShared]
        self.event_dict = {key: torch.cuda.Event() for key in [EventType.Main, EventType.MoeShared]}

        self.enorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

        self.hnorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.hc_mult = config.hc_mult
        if model_config.mapping.enable_attention_dp:
            self.e_proj = Linear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                dtype=config.torch_dtype,
                quant_config=model_config.get_quant_config(),
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
            )
            self.h_proj = Linear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                dtype=config.torch_dtype,
                quant_config=model_config.get_quant_config(),
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
            )
        else:
            self.e_proj = Linear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                dtype=config.torch_dtype,
                tensor_parallel_mode=TensorParallelMode.ROW,
                mapping=model_config.mapping,
                reduce_output=True,
                quant_config=model_config.get_quant_config(),
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
            )
            self.h_proj = Linear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                dtype=config.torch_dtype,
                tensor_parallel_mode=TensorParallelMode.ROW,
                mapping=model_config.mapping,
                reduce_output=True,
                quant_config=model_config.get_quant_config(),
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
            )

        self.shared_head = DeepseekV4MTPHead(model_config)

    def forward(
        self,
        input_ids: torch.IntTensor,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        embed_tokens: Embedding,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        all_rank_num_tokens: Optional[List[int]] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run an MTP layer.

        ``embed_tokens`` is injected by the one-model draft path and shared
        with the target model. ``hidden_states`` is the flattened mHC residual
        from the target or previous MTP layer: [num_tokens, hc_mult * hidden].
        """

        def norm_embeds():
            return self.enorm(embed_tokens(input_ids))  # emdedding

        def norm_hidden():
            return self.hnorm(hidden_states.reshape(-1, self.hc_mult, self.hidden_dim))

        inputs_embeds, hidden_states = maybe_execute_in_parallel(
            norm_embeds,
            norm_hidden,
            self.event_dict[EventType.Main],
            self.event_dict[EventType.MoeShared],
            self.aux_stream,
        )

        # Split hidden_states columnwise based on TP
        tp_size = self.model_config.mapping.tp_size
        tp_rank = self.model_config.mapping.tp_rank
        if tp_size > 1 and not (self.model_config.mapping.enable_attention_dp):
            inputs_embeds = torch.chunk(inputs_embeds, tp_size, dim=-1)[tp_rank].contiguous()
            hidden_states = torch.chunk(hidden_states, tp_size, dim=-1)[tp_rank].contiguous()

        inputs_embeds = self.e_proj(inputs_embeds).unsqueeze(1)
        hidden_states = self.h_proj(hidden_states)
        hidden_states = inputs_embeds + hidden_states

        original_all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        if all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = all_rank_num_tokens
        try:
            hc_state = super().forward(
                position_ids=position_ids,
                hc_state=HCState.resolved(hidden_states),
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                input_ids=input_ids,
                **kwargs,
            )
        finally:
            attn_metadata.all_rank_num_tokens = original_all_rank_num_tokens
        hidden_states = hc_state.residual.flatten(1)

        return hidden_states


class DeepseekV4Model(DecoderModel):
    # Subclass hooks. ``uses_hc_head`` is False for checkpoints that ship no
    # ``hc_head`` weights and collapse the mHC stream some other way (V4.1).
    # ``splits_mhc_boundaries``: the layers compute their mHC coefficients on
    # a stream of their own (V4.1's split boundaries).
    decoder_layer_cls = DeepseekV4DecoderLayer
    uses_hc_head = True
    splits_mhc_boundaries = False

    def __init__(
        self, model_config: ModelConfig[PretrainedConfig], mapping_with_cp: Optional[Mapping] = None
    ):
        super().__init__(model_config)
        config = model_config.pretrained_config
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.hc_mult = config.hc_mult
        # Attention-phase and MoE-phase lanes are sequential within a layer, so the
        # Mla* roles reuse the Moe* slots. Engram keeps its own: it precomputes
        # across the layer rather than inside the MoE phase.
        # The shared expert's stream runs at the decode graphs' priority: the next boundary waits
        # for its output, while the other auxiliary streams stay at or below it.
        shared_priority = decode_stream_priority(model_config.max_num_tokens)
        aux_stream_list = [torch.cuda.Stream(priority=shared_priority)] + [
            torch.cuda.Stream() for _ in range(4)
        ]
        self.aux_stream_dict = {
            AuxStreamType.Attention: aux_stream_list[0],
            AuxStreamType.MoeShared: aux_stream_list[0],
            AuxStreamType.MoeChunkingOverlap: aux_stream_list[1],
            AuxStreamType.MoeBalancer: aux_stream_list[2],
            AuxStreamType.MoeOutputMemset: aux_stream_list[3],
            AuxStreamType.EngramPrecompute: aux_stream_list[4],
            AuxStreamType.MlaCompressor: aux_stream_list[1],
            AuxStreamType.MlaIndexer: aux_stream_list[2],
            AuxStreamType.MlaIndexerAux: aux_stream_list[3],
        }
        if self.splits_mhc_boundaries:
            self.aux_stream_dict[AuxStreamType.MhcCoefficients] = torch.cuda.Stream()

        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            use_masked_embedding_kernel=True,
        )

        self.hc_head = HCHead(config.hc_mult, config.hidden_size) if self.uses_hc_head else None

        # Engram hash provider (optional, for n-gram context augmentation)
        # Must be created before layers so vocab sizes can be stored on config.
        self.engram_hash_provider: Optional[EngramHashProvider] = None
        self.use_engram = getattr(config, "has_engram", False)
        if self.use_engram:
            engram_config = EngramConfig(
                tokenizer_name_or_path=getattr(
                    config, "tokenizer_name_or_path", "deepseek-ai/DeepSeek-V3"
                ),
                engram_vocab_size=config.engram_vocab_size,
                max_ngram_size=config.engram_max_ngram_size,
                n_embed_per_ngram=config.engram_n_embed_per_ngram,
                n_head_per_ngram=config.engram_n_head_per_ngram,
                layer_ids=config.engram_layer_ids,
                pad_id=config.engram_pad_id,
                seed=config.engram_seed,
                kernel_size=config.engram_kernel_size,
                hidden_size=config.hidden_size,
                hc_mult=config.hc_mult,
                norm_eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
            self.engram_hash_provider = EngramHashProvider.for_model(
                engram_config,
                attention_dp=model_config.mapping.enable_attention_dp,
                max_num_tokens=model_config.max_num_tokens or 0,
                max_seq_len=model_config.max_seq_len,
            )
            self.engram_layer_ids = engram_config.layer_ids
            # Store engram config and per-layer vocab sizes on the pretrained config so
            # DeepseekV4DecoderLayer can read them directly from model_config without extra params.
            setattr(config, "engram_config", engram_config)
            engram_vocab_sizes_by_layer = {
                layer_id: [
                    x
                    for y in self.engram_hash_provider.vocab_size_across_layers[layer_id]
                    for x in y
                ]
                for layer_id in engram_config.layer_ids
            }
            setattr(config, "engram_vocab_sizes_by_layer", engram_vocab_sizes_by_layer)

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    model_config,
                    layer_idx,
                    self.aux_stream_dict,
                    mapping_with_cp=mapping_with_cp,
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

    def __pp_init__(self):
        if self.hc_head is not None:
            self.epilogue.append(self.hc_head)
        super().__pp_init__()

    def forward(
        self,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        orig_input_ids: Optional[torch.IntTensor] = None,
        image_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        prologue = None
        if inputs_embeds is None:
            prologue = self._fork_prologue(input_ids)
            inputs_embeds = (
                prologue.inputs_embeds if prologue is not None else self.embed_tokens(input_ids)
            )

        # Engram and token-dependent routing still need IDs after embedding fusion.
        if input_ids is None:
            input_ids = orig_input_ids
            if input_ids is not None and (
                input_ids.ndim != 1 or input_ids.shape[0] != inputs_embeds.shape[0]
            ):
                raise ValueError(
                    "orig_input_ids must be a 1D tensor with one token ID per input embedding"
                )
        if self.use_engram and input_ids is None:
            raise ValueError("Engram requires original token IDs when inputs_embeds are provided")
        if image_mask is not None and (
            image_mask.dtype != torch.bool
            or image_mask.ndim != 1
            or image_mask.shape[0] != inputs_embeds.shape[0]
            or image_mask.device != inputs_embeds.device
        ):
            raise ValueError("image_mask must be a Boolean vector aligned with input embeddings")

        # -----------------------------------------------------------------
        # Engram pre-computation (overlapped with main-stream layer forward)
        #
        # Hash provider internally applies CompressedTokenizer to input_ids,
        # so no separate engram tokenizer input is needed.
        #
        # All precompute() calls are dispatched onto a dedicated engram CUDA
        # stream so they run concurrently with the main stream processing the
        # earlier transformer layers.  A per-layer Event is recorded after
        # each precompute; the main stream waits on the event just before it
        # needs the result for that specific layer.
        # -----------------------------------------------------------------
        engram_embeddings_cache: Optional[Dict] = None
        engram_events: Dict[int, torch.cuda.Event] = {}
        if self.use_engram and self.engram_hash_provider is not None and input_ids is not None:
            hash_cache = self._compute_engram_hashes(
                input_ids,
                position_ids,
                attn_metadata,
                **({"token_mask": ~image_mask} if image_mask is not None else {}),
            )
            engram_embeddings_cache = {}
            engram_start_layers = {
                layer_id: self._engram_precompute_start_layer(layer_id, attn_metadata)
                for layer_id in self.engram_layer_ids
            }

        def launch_engram_precomputes(start_layer: int) -> None:
            if engram_embeddings_cache is None:
                return
            for layer_id in self.engram_layer_ids:
                if engram_start_layers[layer_id] != start_layer:
                    continue
                engram_mod = self.layers[layer_id].engram
                if engram_mod is not None:
                    # precompute() dispatches onto the engram stream internally and
                    # records sync_event; the main stream will wait on it before use.
                    engram_embeddings_cache[layer_id] = self._precompute_engram(
                        layer_id, hash_cache[layer_id], inputs_embeds.dtype, attn_metadata
                    )
                    engram_events[layer_id] = engram_mod.sync_event

        launch_engram_precomputes(0)

        replay_at, replay_plan = self._plan_bounded_replay(
            attn_metadata,
            # Conservative default: a caller that does not say assumes it wants
            # every row's hidden state, which rules bounded replay out.
            bool(kwargs.get("all_token_states_required", True)),
            requests=kwargs.get("context_requests"),
        )
        remote_tail_at = self._remote_tail_boundary(attn_metadata)
        if prologue is not None and (replay_at is not None or remote_tail_at is not None):
            # A row-changing boundary reads the embedding on this stream.
            prologue.join(None)

        # The layers before the replay boundary may run as one unit (a CUDA graph).
        encoder = self._run_encoder_layers(
            attn_metadata,
            inputs_embeds,
            position_ids,
            input_ids,
            replay_at=replay_at,
            image_mask=image_mask,
            engram=(
                None
                if engram_embeddings_cache is None
                else (engram_embeddings_cache, engram_events, launch_engram_precomputes)
            ),
        )
        first_layer = 0
        if encoder is not None:
            hc_state, first_layer = encoder
        else:
            mapping = self.model_config.mapping
            if mapping.has_pp() and not mapping.is_first_pp_rank():
                hidden_states = torch.empty(
                    inputs_embeds.shape[0],
                    self.hc_mult,
                    inputs_embeds.shape[1],
                    dtype=inputs_embeds.dtype,
                    device=inputs_embeds.device,
                )
            elif prologue is not None:
                hidden_states = prologue.join(engram_embeddings_cache)
            else:
                hidden_states = torch.stack([inputs_embeds] * self.hc_mult, dim=1)

            # ``hc_state`` carries the mHC pipeline state across layers. Layer 0
            # receives the initial residual tensor and bootstraps via
            # hc_attn.pre_mapping ("hc_pre"). Every later layer receives an
            # ``HCState``. In fused mode the state is "deferred" (prior layer's
            # hc_ffn.post_mapping is folded into this layer's hc_attn.fused_hc);
            # in unfused mode the state is "resolved" (residual already
            # post-mapped). After the last layer, a deferred state is closed with
            # a standalone hc_post; a resolved state feeds hc_head directly.
            hc_state = self._init_hc_state(hidden_states)

        engram_kv_cache: dict[int, Any] = {}
        for idx in range(first_layer, self.num_hidden_layers):
            decoder_layer = self.layers[idx]
            if idx:
                launch_engram_precomputes(idx)
            if idx == remote_tail_at:
                boundary_output, hc_state = self._enter_remote_tail_boundary(
                    attn_metadata, hc_state
                )
                if boundary_output is not None:
                    return boundary_output
            if idx == replay_at:
                position_ids, input_ids, hc_state = self._enter_bounded_replay(
                    replay_plan, attn_metadata, position_ids, input_ids, hc_state
                )
                if image_mask is not None and replay_plan.replays_local_tokens:
                    image_mask = image_mask.index_select(0, replay_plan.rows)
                hc_state = self._run_replayed_layers(
                    idx,
                    attn_metadata,
                    position_ids,
                    input_ids,
                    hc_state,
                    spec_metadata=spec_metadata,
                    **({"image_mask": image_mask} if image_mask is not None else {}),
                )
                break

            # Speculative batches only without a row-changing boundary in this forward.
            if engram_embeddings_cache is not None and (
                spec_metadata is None or (replay_at is None and remote_tail_at is None)
            ):
                engram_kv_cache.update(self._precompute_engram_kv(idx, engram_embeddings_cache))

            engram_embeddings = None
            if engram_embeddings_cache is not None and idx in engram_embeddings_cache:
                # Sync: ensure the engram stream has finished precompute for this layer
                # before the main stream reads the result. There is no event when
                # the module was built without a side stream -- the precompute
                # already ran on this stream, in order.
                if engram_events[idx] is not None:
                    engram_events[idx].wait(torch.cuda.current_stream())
                engram_embeddings = engram_embeddings_cache[idx]

            engram_kwargs = {}
            if engram_embeddings_cache is not None:
                callback = self._engram_after_attention_callback(
                    idx, engram_embeddings_cache, attn_metadata
                )
                if callback is not None:
                    engram_kwargs["after_attention_callback"] = callback
            if idx in engram_kv_cache:
                engram_kwargs["precomputed_engram_kv"] = engram_kv_cache.pop(idx)
            hc_state = decoder_layer(
                position_ids=position_ids,
                hc_state=hc_state,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                input_ids=input_ids,
                engram_embeddings=engram_embeddings,
                **({"image_mask": image_mask} if image_mask is not None else {}),
                **engram_kwargs,
            )

        hidden_states = self._finalize_hc_state(hc_state)
        if replay_plan is not None:
            hidden_states = self._exit_bounded_replay(replay_plan, attn_metadata, hidden_states)
        return hidden_states

    def _compute_engram_hashes(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        *,
        token_mask: Optional[torch.Tensor] = None,
    ) -> Dict[int, torch.Tensor]:
        """Hash local tokens while preserving each request's n-gram history."""
        return self.engram_hash_provider.compute_hashes(
            input_ids.view(-1),
            seq_lens=attn_metadata.seq_lens_cuda,
            position_ids=position_ids,
            request_ids=attn_metadata.request_ids,
            seq_lens_host=attn_metadata.seq_lens,
            max_seq_len=getattr(attn_metadata.kv_cache_manager, "max_seq_len", None),
            graph_shape=getattr(attn_metadata, "is_cuda_graph", False),
            **({"token_mask": token_mask} if token_mask is not None else {}),
        )

    def _engram_precompute_start_layer(
        self, layer_id: int, attn_metadata: DeepseekV4TrtllmAttentionMetadata
    ) -> int:
        """Return the layer before which ``layer_id``'s Engram lookup is launched."""
        return 0

    def _engram_after_attention_callback(
        self,
        layer_idx: int,
        embeddings: dict[int, Any],
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
    ) -> Callable[[], None] | None:
        """Return work to run between layer ``layer_idx``'s attention and MoE, if any."""
        return None

    def _precompute_engram(
        self,
        layer_id: int,
        hash_indices: torch.Tensor,
        dtype: torch.dtype,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
    ) -> torch.Tensor:
        """Launch a lookup; sharded variants may first redistribute hash rows."""
        return self.layers[layer_id].engram.precompute(hash_indices, dtype=dtype)

    def _precompute_engram_kv(
        self, layer_idx: int, embeddings: dict[int, torch.Tensor]
    ) -> dict[int, Any]:
        """Launch later layers' Engram projections before this layer, if any: ``{layer_id: kv}``."""
        return {}

    # ------------------------------------------------------------------
    # Bounded-replay boundary hooks
    # ------------------------------------------------------------------
    # DeepSeek-V4.1 §3.2.2 re-runs the decoder half of the stack over only the
    # last ``n_win`` tokens of each prompt. The hooks below are where that
    # second pass begins and ends; V4 itself never takes one, so its cost here is
    # one integer compare per layer.
    #
    # They live on the base class rather than in a V4.1 ``forward`` override for
    # the same reason as the mHC hooks below: overriding ``forward`` would copy
    # ~90 lines of engram precompute, PP branching and loop that are identical
    # between the two generations and would then drift apart.

    def _plan_bounded_replay(self, attn_metadata, all_token_states_required: bool, requests=None):
        """``(split, plan)`` if this batch replays a suffix of the stack, else ``(None, None)``.

        V4 always answers ``(None, None)``: every one of its layers owns a
        compressor, so no suffix of the stack can be re-run over a short window --
        a truncated pass would publish truncated compressed KV, which is the one
        thing the scheme may not do. V4.1 concentrates all compression in its
        encoder half, which is what makes the suffix replayable at all.
        """
        return None, None

    def _remote_tail_boundary(self, attn_metadata) -> Optional[int]:
        """Layer at which a disaggregated remote-tail handoff occurs."""
        return None

    def _enter_remote_tail_boundary(
        self, attn_metadata, hc_state: HCState
    ) -> tuple[torch.Tensor | None, HCState]:
        """Return source output states, or ``None`` and the state for decoder replay."""
        raise NotImplementedError

    def _enter_bounded_replay(self, plan, attn_metadata, position_ids, input_ids, hc_state):
        """Re-index the per-token state the replayed layers will read.

        Never called on V4, because :meth:`_plan_bounded_replay` never returns a
        split. Returns the three per-token carriers narrowed to the replayed rows.
        """
        raise NotImplementedError

    def _run_encoder_layers(
        self,
        attn_metadata,
        inputs_embeds,
        position_ids,
        input_ids,
        *,
        replay_at,
        image_mask=None,
        engram=None,
    ):
        """Optionally run the layers before ``replay_at`` as one unit (e.g. a CUDA graph).

        ``engram`` is the forward's ``(lookups, events, launcher)``. Returns the state after
        those layers and the next layer's index, or ``None`` to run them in the layer loop.
        V4 never replays a suffix, so it always declines.
        """
        return None

    def _run_replayed_layers(
        self, start, attn_metadata, position_ids, input_ids, hc_state, **layer_kwargs
    ):
        """Run layers ``start..`` on the replayed rows; ``layer_kwargs`` reach every layer.

        Replay is refused when one of these layers has Engram, so none takes Engram inputs.
        """
        for layer in self.layers[start : self.num_hidden_layers]:
            hc_state = layer(
                position_ids=position_ids,
                hc_state=hc_state,
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                **layer_kwargs,
            )
        return hc_state

    def _exit_bounded_replay(self, plan, attn_metadata, hidden_states):
        """Restore encoder-pass shape and metadata after a successful replayed suffix.

        Never called on V4. Returns ``hidden_states`` back at the encoder pass's
        row count and restores the matching metadata for downstream consumers.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # mHC stream boundary hooks
    # ------------------------------------------------------------------
    # The two ends of the residual loop are the only places V4 and V4.1 differ
    # in this method; everything between them (engram precompute + per-layer
    # event waits, the PP-rank branch, the layer loop) is identical. Factoring
    # them out keeps V4.1 from having to copy ~90 lines that would then drift.

    def _fork_prologue(self, input_ids: torch.Tensor) -> Any:
        """None, or the embedding and the stacked residual launched on a side stream: ``inputs_embeds``
        and ``join(engram_embeddings)``, which returns the residual joined to the current stream."""
        return None

    def _init_hc_state(self, hidden_states: torch.Tensor):
        """Seed the inter-layer mHC state from the ``[N, mult, hidden]`` stream.

        V4 hands layer 0 the raw tensor: its ``is_first_layer`` branch in
        ``_entry_boundary`` bootstraps the stream with a plain ``pre_mapping``,
        and there is no lagged coefficient to carry in. Overridden by V4.1,
        which must supply an identity ``pre_mix`` because *every* one of its
        sublayers collapses with a ``pre`` computed by its predecessor.
        """
        return hidden_states

    def _finalize_hc_state(self, hc_state) -> torch.Tensor:
        """Close the mHC stream into the tensor the logits processor expects.

        V4 hands the un-collapsed stream downstream flattened to
        ``[N, mult * hidden]`` because its ``hc_head`` does the collapse (fused
        with the final norm). V4.1 ships no ``hc_head`` -- see ``uses_hc_head``
        -- so it overrides this to collapse with the last layer's trailing
        ``pre`` and return plain ``[N, hidden]``, which is the other input shape
        ``DeepseekV4LogitsProcessor`` accepts.
        """
        return hc_state.residual.flatten(1)


# The step-loop hooks validated on DeepSeek-V4 and V4.1.
_DEEPSEEK_V4_RUNTIME_HOOKS = RuntimeHooks(
    stage_decode_inputs=True,
    prioritize_decode_graphs=True,
    disagg_gen_prefetch_requests=4,
    disagg_gen_overlap_prefetch=OverlapPrefetch(attention_tp=8, moe_ep=2, batch_size=4),
    prompts_to_owners=True,
)
_DEEPSEEK_V4_SPEC_RUNTIME_HOOKS = RuntimeHooks(
    stage_decode_inputs=True,
    prioritize_decode_graphs=True,
    disagg_gen_prefetch_requests=4,
    disagg_gen_overlap_prefetch=OverlapPrefetch(attention_tp=8, moe_ep=2, batch_size=4),
    loop_on_execution_stream=True,
    prompts_to_owners=True,
    skip_adp_count_gather=True,
    skip_verify_row_gather=True,
)


@register_auto_model("DeepseekV4ForCausalLM")
class DeepseekV4ForCausalLM(SpecDecOneEngineForCausalLM[DeepseekV4Model, PretrainedConfig]):
    # Subclass hooks, so a variant can swap the model / logits path without
    # duplicating the CP-remap, quant-normalization and MTP wiring in __init__.
    model_cls = DeepseekV4Model
    logits_processor_cls = DeepseekV4LogitsProcessor
    weight_loader_cls = DeepseekV4WeightLoader

    supports_prompt_embeds = True

    def prompt_embeds_config_unsupported_reason(self) -> Optional[str]:
        """Engram configs stay refused until they are validated with embedding rows."""
        if self.model.use_engram:
            return "Engram has not been validated with prompt_embeds"
        return None

    def prompt_embeds_model_inputs(
        self, input_ids: torch.Tensor, embed_rows: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Hash routing reads ids; embedding rows route on their placeholder id."""
        return {"orig_input_ids": input_ids}

    @classmethod
    def supports_ragged_verification(cls, model_config: ModelConfig[PretrainedConfig]) -> bool:
        """Validated with the DSpark draft embedded in the target checkpoint."""
        return bool(getattr(model_config.spec_config, "draft_is_embedded_in_target", False))

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """Staged decode inputs and priority decode graphs; speculative decoding also runs
        the overlap loop on the execution stream."""
        if self.spec_config is not None:
            return _DEEPSEEK_V4_SPEC_RUNTIME_HOOKS
        return _DEEPSEEK_V4_RUNTIME_HOOKS

    @classmethod
    def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
        kv_cache_defaults = {
            "tokens_per_block": 128,
            "enable_swa_scratch_reuse": True,
        }
        if get_sm_version() == 90:
            kv_cache_defaults["dtype"] = "fp8_ds_mla"
        elif llm_args is not None and llm_args.kv_cache_config.dtype == "fp8_ds_mla":
            kv_cache_defaults["tokens_per_block"] = 256
        return {
            "kv_cache_config": kv_cache_defaults,
            "use_cute_dsl_blockscaling_mm": get_sm_version() == 107,
        }

    @classmethod
    def get_preferred_kv_cache_manager_version(
        cls, pretrained_config: object | None = None
    ) -> Literal["V2"]:
        """Prefer KV cache manager V2 for DeepSeek-V4."""
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(
        cls, pretrained_config: object | None = None
    ) -> Literal["PYTHON"]:
        """Prefer the Python transceiver in disaggregated serving.

        DeepSeek-V4 runs DeepseekV4CacheManager, a KVCacheManagerV2
        subclass that the C++ transceiver cannot drive; the disaggregated
        tests pin NIXL + PYTHON for the same reason. This routes the
        fully-'auto' path to that combination.
        """
        return "PYTHON"

    @staticmethod
    def get_mtp_hidden_size(pretrained_config: Any) -> Optional[int]:
        """Return the flattened mHC hidden width passed to MTP."""
        hidden_size = getattr(pretrained_config, "hidden_size", None)
        if hidden_size is None:
            return None
        return hidden_size * getattr(pretrained_config, "hc_mult", 1)

    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        model_config = _normalize_deepseek_v4_nvfp4_mixed_precision_config(model_config)
        self.mapping_with_cp = None
        # Note: Currently the usage of mapping is all over the place making its usage brittle
        # in this file. As a temporary WAR, we hold on to an original copy of mapping when CP
        # is in action. This shall be passed on to attention which is the only layer that's
        # affected by CP. For other layers, CP ranks are repurposed to TP. This shall be undone
        # at the end of __init__.
        if model_config.mapping.has_cp_helix():
            print(
                "[DeepseekV4ForCausalLM::__init__] Repurposing KVP ranks to TP while keeping other details the same."
            )
            self.mapping_with_cp = copy.deepcopy(model_config.mapping)
            # Repurpose KVP ranks to TP while keeping other details the same.
            model_config._frozen = False
            model_config.mapping = model_config.mapping.repurpose_helix_cp_to_tp()
            model_config._frozen = True

        # Rename some keys of quant_config_dict to support legacy checkpoints
        if model_config.quant_config_dict is not None:
            model_config = copy.deepcopy(model_config)
            quant_config_dict = {}
            for key, val in model_config.quant_config_dict.items():
                key_split = key.split(".")
                if key_split[-1] == "fused_a":
                    key = ".".join(key_split[:-1] + ["kv_a_proj_with_mqa"])
                quant_config_dict[key] = val
            model_config._frozen = False
            model_config.quant_config_dict = quant_config_dict
            model_config._frozen = True

        super().__init__(
            model=self.model_cls(model_config, mapping_with_cp=self.mapping_with_cp),
            model_config=model_config,
        )
        # FP8 block-scale projections race the small-M kernel against the quantized GEMM; on SM107
        # prefill-sized MXFP8 projections run on the CuTe DSL GEMM.
        for module in self.modules():
            if isinstance(module, Linear):
                module.use_fp8_small_m_gemm = True
                module.use_sm107_mxfp8_prefill_gemm = True
        self.logits_processor = self.logits_processor_cls(
            model_config, self.model.hc_head, self.model.norm
        )

        # Exclude Engram weights from quantization.  Engram embedding tables
        # and small linear projections are not suited for NVFP4/FP8 quant.
        if getattr(self.config, "has_engram", False):
            if model_config.quant_config.exclude_modules is None:
                model_config.quant_config.exclude_modules = []
            model_config.quant_config.exclude_modules.append("*engram*")

        self.model_nextn = 0
        if (
            model_config.spec_config is not None
            and model_config.spec_config.spec_dec_mode.is_mtp_one_model()
        ):
            mtp_config: "MTPDecodingConfig" = model_config.spec_config
            self.model_nextn = mtp_config.num_nextn_predict_layers
            ckpt_nextn = self.config.num_nextn_predict_layers
            self.num_hidden_layers = self.config.num_hidden_layers
            assert ckpt_nextn > 0, "There is not MTP modules in the checkpoint."
            if ckpt_nextn == 1 and not mtp_config.use_mtp_vanilla:
                pass
            else:
                # modify the QuantConfig to support duplicated mtp layers
                if model_config.quant_config.exclude_modules is not None:
                    extend_exclude_modules = []
                    for model_mtp_idx in range(
                        self.num_hidden_layers, self.num_hidden_layers + self.model_nextn
                    ):
                        ckpt_mtp_idx = (
                            model_mtp_idx - self.num_hidden_layers
                        ) % ckpt_nextn + self.num_hidden_layers
                        model_prefix = f"model.layers.{model_mtp_idx}"
                        ckpt_prefix = f"model.layers.{ckpt_mtp_idx}"
                        for exclude_module in model_config.quant_config.exclude_modules:
                            if ckpt_prefix in exclude_module and model_prefix not in exclude_module:
                                extend_exclude_modules.append(
                                    exclude_module.replace(ckpt_prefix, model_prefix)
                                )
                    self.model_config.quant_config.exclude_modules.extend(extend_exclude_modules)
            self.model.layers.extend(self.draft_model.mtp_layers)

        # Undo any manipulations done to mapping.
        if self.mapping_with_cp is not None:
            print("[DeepseekV4ForCausalLM::__init__] Restoring original mapping.")
            model_config._frozen = False
            model_config.mapping = self.mapping_with_cp
            model_config._frozen = True

    def prepare_disagg_generation_request(self, request: "LlmRequest") -> None:
        """Restore the token lookback that is not part of the transferred KV pools."""
        provider = self.model.engram_hash_provider
        if provider is None or not self.model.use_engram:
            return
        end = request.prompt_len
        start = max(0, end - provider.config.max_ngram_size + 1)
        provider.queue_history_seed(
            request.py_request_id, start, request.get_tokens_range(0, start, end)
        )

    def release_request_state(self, request_id: int) -> None:
        """Release model-local Engram state, including an unconsumed disagg seed."""
        provider = self.model.engram_hash_provider
        if provider is not None:
            provider.release_request_state(request_id)

    def register_cuda_graph_pre_replay_hooks(self, runner) -> None:
        """Refresh the Engram n-gram hashes at every replay boundary.

        ``DeepseekV4Model.forward`` computes the hashes and ``precompute()`` reads them, so
        the captured graph holds the *addresses* of those buffers while the only code that
        writes them lives inside the forward. A replay runs no Python, so without this hook
        every graphed decode step injects, at the Engram layers, embeddings looked up from
        whichever tokens the last eager forward happened to see. Measured on 8 ranks: a run
        of 15 consecutive replays over 15 distinct inputs yields one distinct hash value,
        and it flips an argmax on a shared trajectory.

        Registered unconditionally but a no-op unless Engram is on, so a model without it
        pays one ``getattr`` per replay.
        """
        provider = getattr(self.model, "engram_hash_provider", None)
        if provider is None or not getattr(self.model, "use_engram", False):
            return

        def _refresh(
            key, num_tokens: int, static_tensors: Dict[str, Any], current_inputs: Dict[str, Any]
        ) -> None:
            input_ids = current_inputs.get("input_ids")
            if input_ids is None:
                return
            real_num_tokens = input_ids.shape[0]
            attn_metadata = current_inputs.get("attn_metadata")
            if attn_metadata is None:
                return
            position_ids = static_tensors.get("position_ids")
            provider.refresh_captured_hashes(
                static_tensors["input_ids"][:real_num_tokens],
                seq_lens=attn_metadata.seq_lens_cuda,
                position_ids=(
                    None if position_ids is None else position_ids[..., :real_num_tokens]
                ),
                request_ids=attn_metadata.request_ids,
                seq_lens_host=attn_metadata.seq_lens,
                max_seq_len=getattr(attn_metadata.kv_cache_manager, "max_seq_len", None),
                padded_num_tokens=num_tokens,
            )

        runner.register_pre_replay_hook(_refresh)

    def forward(
        self,
        attn_metadata: DeepseekV4TrtllmAttentionMetadata,
        input_ids: torch.IntTensor = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        return super().forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            return_context_logits=return_context_logits,
            **kwargs,
        )

    def load_weights(self, weights: Dict, allow_partial_loading: bool = False) -> None:
        """Load checkpoint weights into this model.

        Args:
            weights: Mapping of checkpoint keys to tensors or lazy slices.
            allow_partial_loading: Allow incremental bucketed refit reloads.
        """
        weight_loader = self.weight_loader_cls(self)
        weight_loader.load_weights(weights, allow_partial_loading=allow_partial_loading)

    def _post_load_decoder_layers(self) -> nn.ModuleList:
        return self.model.layers[: self.config.num_hidden_layers]

    def _clear_partial_staging(self) -> None:
        staged = self.__dict__.get("_v4_partial_moe_staging")
        if staged:
            staged.clear()

    def pre_reload_weights(self) -> None:
        self._clear_partial_staging()

    def abort_update_weights(self) -> None:
        self._clear_partial_staging()

    def post_load_weights(self):
        moe_staged = self.__dict__.get("_v4_partial_moe_staging")
        if moe_staged:
            leftover = [f"moe:{k}" for k in sorted(moe_staged)]
            self._clear_partial_staging()
            raise ValueError(
                "DeepSeek-V4 partial weight update finished with incomplete staged "
                f"weights: {leftover[:8]}"
            )
        super().post_load_weights()
        layers = self._post_load_decoder_layers()
        last_idx = len(layers) - 1
        for idx, layer in enumerate(layers):
            if idx == last_idx:
                # The V4 logits path is HCHead -> model.norm -> lm_head, so
                # the final decoder layer must not fold model.norm into MoE.
                layer.next_layer_layernorm = None
                layer.fusion_config.POST_MOE_FUSION = False
                layer.defer_post_mapping = False
            else:
                next_layer = layers[idx + 1]
                layer.next_layer_layernorm = next_layer.input_layernorm
                # Defer this layer's hc_ffn.post_mapping into the next layer's
                # hc_attn.fused_hc only if that next layer can actually absorb
                # it: fused_hc enabled on both sides, and no engram at the
                # next layer's entry (engram needs the materialized residual
                # before pre_mapping runs).
                layer.defer_post_mapping = (
                    layer.enable_fused_hc
                    and next_layer.enable_fused_hc
                    and next_layer.engram is None
                )
        # DSpark loads first. Reuse its decisions for matching MegaMoE combine formats.
        draft = getattr(self, "draft_model", None)
        draft_layers = getattr(draft, "mtp_layers", None) or []
        dspark = getattr(draft, "dspark_model", None)
        fuse_megamoe_shared_experts(
            [*layers, *draft_layers],
            required=getattr(dspark, "megamoe_shared_expert_fusion", None),
        )
