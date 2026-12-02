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
import math
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

import torch
import triton
import triton.language as tl
from torch import nn
from tqdm import tqdm
from transformers import PretrainedConfig

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._ipc_utils import can_access_peer
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._utils import get_sm_version, is_sm_100f, is_sm_120f
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from tensorrt_llm._torch.attention.backends.interface import PositionalEmbeddingParams, RopeParams
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.mla import MLA
from tensorrt_llm._torch.distributed import (
    AllReduce,
    AllReduceFusionOp,
    AllReduceParams,
    MoEAllReduce,
    MoEAllReduceParams,
    allgather,
)
from tensorrt_llm._torch.mmap_utils import pageout_file_backed_regions
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer
from tensorrt_llm._torch.modules.embedding import Embedding, embedding_gather_hc
from tensorrt_llm._torch.modules.engram import Engram, EngramConfig, EngramHashProvider
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode, WeightsLoadingConfig
from .ops.mhc.hyper_connection import HCHead, HCState, mHC
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream, maybe_execute_in_parallel
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.moe.fused_moe import (
    DEFAULT_MOE_ACTIVATION,
    DeepSeekV4MoeRoutingMethod,
    MoEWeightLoadingMode,
    SwigluActivation,
    create_moe,
    is_moe_weight_owner,
)
from tensorrt_llm._torch.peft.lora.layer import LoraLayer
from tensorrt_llm._torch.speculative import SpecMetadata, get_num_extra_kv_tokens
from tensorrt_llm._torch.utils import (
    AuxStreamType,
    EventType,
    Fp4QuantizedTensor,
    create_lm_head_tp_mapping,
    replace_parameter_and_save_metadata,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import (
    DecoderModel,
    EagerFusionConfig,
    filter_weights,
    layerwise_moe_quant_config,
)
from .native import native_ops  # target-owned C++ ops
from .ops.comm.ipc import ipc_combine
from .ops.moe import weights as czie_moe_weights
from .ops.moe.prefill import prepare_routed_moe_prefill, routed_moe_prefill, warmup_routed_moe_prefill

# Decode MoE all-reduce early trigger (idea 208). At decode M <= 8 the MoE output all-reduce
# (DeepseekV4MoE.forward -> self.allreduce) triggers its PDL dependents right after its own
# griddepcontrol.wait instead of at its end, so the next boundary's kernels (the hc_attn mHC K1
# and the wq_a||wkv / q_norm+wq_b low-M GEMMs behind it) launch and stage their constant weights
# while the lamport all-reduce polls its peers. Every consumer still reads the all-reduce output
# only after its own griddepcontrol.wait (or is a plain, fully ordered launch), so the output is
# unchanged. Row counts above 8 (prefill, the 128-row tail-MoE replay) keep the end trigger.
_MOE_AR_EARLY_TRIGGER_MAX_TOKENS = 8


def _moe_ar_trigger_at_end(num_tokens: int) -> bool:
    """``trigger_completion_at_end`` of the MoE output all-reduce for ``num_tokens`` rows."""
    return not (0 < num_tokens <= _MOE_AR_EARLY_TRIGGER_MAX_TOKENS)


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


def _remap_deepseek_v4_checkpoint_keys(
    weights: Dict, num_hidden_layers: int, kv_lora_rank: int = 448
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
      * Routed experts can use either FP8 block scales or the packed MXFP4
        layout. The first routed expert weight determines the scale suffix used
        for all routed expert tensors in the shard.
      * ``self_attn.o_a_proj`` is loaded by the DeepSeek-V4 loader because it
        is a direct MLA parameter, not a child Linear module.
      * ``mtp.0.head.weight`` is dropped — DeepSeekV4MTP reuses the main
        ``lm_head`` via ``shared_head``. Flash omits this key entirely; Flash-Base
        carries it but matches the main head, so we let the main head win.
    """
    mtp_layer_prefix = f"model.layers.{num_hidden_layers}"
    routed_moe_scale_name = _get_deepseek_v4_routed_moe_scale_name(weights, "layers.")

    def _rename_layer_subkey(rest: str) -> Optional[str]:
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
            new_sub = _rename_deepseek_v4_ffn_subkey(rest[len("ffn.") :], routed_moe_scale_name)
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

    def _emit_or_collect(model_key: str, tensor: torch.Tensor):
        """Route a (model_key, tensor) pair and collect compressor fusions."""
        if ".compressor." in model_key and (
            model_key.endswith(".wkv.weight") or model_key.endswith(".wgate.weight")
        ):
            part = "wkv" if model_key.endswith(".wkv.weight") else "wgate"
            _record_compressor_part(model_key, part, tensor)
            return
        tensor = _maybe_view_deepseek_v4_routed_moe_tensor(model_key, tensor, routed_moe_scale_name)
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
                new_rest = _rename_layer_subkey(rest)
                if new_rest is None:
                    continue
                _emit_or_collect(f"{mtp_layer_prefix}.{new_rest}", v)
            continue

        # layers.<i>.* — route to model.layers.<i>.*
        if k.startswith("layers."):
            parts = k.split(".", 2)
            if len(parts) < 3:
                continue
            layer_idx, rest = parts[1], parts[2]
            new_rest = _rename_layer_subkey(rest)
            if new_rest is None:
                continue
            _emit_or_collect(f"model.layers.{layer_idx}.{new_rest}", v)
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

    def load_weights(self, weights: Dict, skip_modules: List[str] = []):
        # Opt-in WAR (TRTLLM_PINNED_WEIGHT_STAGING=1) for drivers where
        # pageable H2D copies stall during weight loading; staging buffers
        # are freed on scope exit. See pinned_weight_staging.py.
        from tensorrt_llm._torch import pinned_weight_staging

        with pinned_weight_staging.staging_scope():
            return self._load_weights_impl(weights, skip_modules=skip_modules)

    def _load_weights_impl(self, weights: Dict, skip_modules: List[str] = []):
        # If the checkpoint uses raw DS-V4 keys (layers.X.attn.wkv.weight,
        # mtp.0.*, embed.weight, head.weight), rewrite them to the model's
        # named-parameter keys before iterating modules. The detection is by
        # presence of any top-level "layers." key; HF-style checkpoints use
        # "model.layers." and skip this branch.
        if any(k == "embed.weight" or k.startswith("layers.") for k in weights):
            remapped_weights = self.remap_checkpoint_keys(
                weights,
                num_hidden_layers=self.config.num_hidden_layers,
                kv_lora_rank=self.config.kv_lora_rank,
            )
            weights = ConsumableWeightsDict.take_ownership(weights, remapped_weights)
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
            if not all(k in weights for k in keys.values()):
                return False
            for attr, key in keys.items():
                getattr(module, attr).data.copy_(weights[key][:])
            return True

        for name, module in tqdm(all_named_modules.items(), desc="Loading weights"):
            if name.startswith("draft_model"):
                continue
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

            if names[-1] == "mqa":
                parent_attn_name = ".".join(names[:-1])
                attn_sink_key = f"{parent_attn_name}.attn_sink"
                if attn_sink_key in weights:
                    sink_full = weights[attn_sink_key][:]
                    if not self.model_config.mapping.enable_attention_dp:
                        sink_full = split(sink_full, tp_size, tp_rank)
                    sink_full = sink_full.to(torch.float32).cuda()
                    module.attn_sink = nn.Parameter(sink_full, requires_grad=False)
                continue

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
                    if mark_consumed:
                        weights.mark_consumed(name)
                elif names[-1] == "kv_a_proj_with_mqa":
                    nvfp4_fused_a = (
                        self.model_config.get_quant_config().layer_quant_mode.has_nvfp4()
                        and weights[f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight"].dtype
                        == fp4_utils.float4_e2m1x2
                        and weights[f"{'.'.join(names[:-1])}.q_a_proj.weight"].dtype
                        == fp4_utils.float4_e2m1x2
                    )
                    if nvfp4_fused_a:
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
                        kv_a_proj_with_mqa = weights[
                            f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight"
                        ][:]

                        if not is_lite:
                            q_a_proj = weights[f"{'.'.join(names[:-1])}.q_a_proj.weight"][:]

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
                    else:
                        fused_a = weights[f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight"][:]
                        if not is_lite:
                            q_a_proj = weights[f"{'.'.join(names[:-1])}.q_a_proj.weight"][:]
                            fused_a = torch.cat([q_a_proj, fused_a], dim=0)

                        if f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight_scale_inv" in weights:
                            fused_a_scale = weights[
                                f"{'.'.join(names[:-1])}.kv_a_proj_with_mqa.weight_scale_inv"
                            ]
                            if not is_lite:
                                q_a_proj_scale = weights[
                                    f"{'.'.join(names[:-1])}.q_a_proj.weight_scale_inv"
                                ][:]
                                fused_a_scale = torch.cat([q_a_proj_scale, fused_a_scale], dim=0)

                            _copy_deepseek_v4_fused_a_weight_scale(module, fused_a, fused_a_scale)
                        # For DeepseekV32: kv_a_proj_with_mqa is oversized
                        # to include indexer k weights, which is filled in post_load_weights.
                        module.weight.data[0 : fused_a.shape[0]].copy_(fused_a)
                    if mark_consumed:
                        parent_prefix = ".".join(names[:-1])
                        weights.mark_consumed(f"{parent_prefix}.kv_a_proj_with_mqa")
                        if not is_lite:
                            weights.mark_consumed(f"{parent_prefix}.q_a_proj")
                elif names[-1] in params_map:
                    module_weights = []
                    for new_name in params_map[names[-1]]:
                        module_weights.append(
                            filter_weights(".".join(names[:-1] + [new_name]), weights)
                        )
                    module.load_weights(weights=module_weights)
                    if mark_consumed:
                        for src_name in params_map[names[-1]]:
                            weights.mark_consumed(".".join(names[:-1] + [src_name]))
                elif names[-1] == "experts":
                    module_weights = filter_weights(name, weights)
                    module_weights = rename_moe_weight(
                        module_weights,
                        {
                            "down_proj": "w2",
                            "up_proj": "w3",
                            "gate_proj": "w1",
                        },
                    )
                    module.load_weights(weights=[module_weights])
                    if mark_consumed:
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
                    module_weights = rename_moe_weight(
                        module_weights,
                        {
                            "down_proj": "w2",
                            "up_proj": "w3",
                            "gate_proj": "w1",
                        },
                    )
                    module.load_weights(weights=[module_weights])
                    if mark_consumed:
                        weights.mark_consumed(parent_name)
                elif names[-1] == "self_attn":
                    if f"{name}.o_a_proj" in weights:
                        load_o_a_proj(name, module)
                    attn_sink_key = f"{name}.attn_sink"
                    if attn_sink_key in weights:
                        sink_full = weights[attn_sink_key][:]
                        if not self.model_config.mapping.enable_attention_dp:
                            sink_full = split(sink_full, tp_size, tp_rank)
                        sink_full = sink_full.to(torch.float32).cuda()
                        module.mqa.attn_sink = nn.Parameter(sink_full, requires_grad=False)
                    continue
                elif names[-1] == "mqa":
                    # DeepseekV4TrtllmAttention owns the optional attn_sink
                    # (per-head fp32, already TP-sharded). The checkpoint key
                    # uses the parent attention module name, not the .mqa
                    # suffix. When the key is absent we leave module.attn_sink
                    # as None so DeepseekV4TrtllmAttention.forward does not pass
                    # attention_sinks to the kernel.
                    parent_attn_name = ".".join(names[:-1])
                    attn_sink_key = f"{parent_attn_name}.attn_sink"
                    if attn_sink_key in weights:
                        sink_full = weights[attn_sink_key][:]
                        if not self.model_config.mapping.enable_attention_dp:
                            sink_full = split(sink_full, tp_size, tp_rank)
                        sink_full = sink_full.to(torch.float32).cuda()
                        module.attn_sink = nn.Parameter(sink_full, requires_grad=False)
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
                    module_weights = filter_weights(name, weights)
                    if hasattr(module, "load_weights"):
                        try:
                            module.load_weights(weights=[module_weights])
                        except (AssertionError, KeyError) as error:
                            raise RuntimeError(
                                f"Failed loading {name} ({type(module).__name__}); "
                                f"checkpoint fields: {list(module_weights)}"
                            ) from error
                    else:
                        for n, p in module.named_parameters():
                            p.data.copy_(module_weights[n][:])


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
    ) -> torch.Tensor:
        if not self.model_config.mapping.is_last_pp_rank():
            return lm_head(hidden_states).float()

        if not return_context_logits:
            if attn_metadata is not None:
                hidden_states = _get_last_token_states(hidden_states, attn_metadata)
            else:
                hidden_states = hidden_states[-1]

        if self._hc_head is not None:
            hidden_states = hidden_states.reshape(-1, self.hc_mult, self.hidden_dim)
            hidden_states = self._hc_head(hidden_states)
        hidden_states = self._norm(hidden_states)
        return lm_head(hidden_states).float()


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


# Decode (1..8 tokens, top-k routed, no image mask): DeepseekV4Gate.fused_forward runs the router GEMV and the top-6
# gate in one launch (bitwise dsv3_router_gemm_op + gate_forward).
# Stage 2 at M <= this many tokens: the same launch's last CTA also writes the SM12x FlashInfer decode chain's route
# (route_assign_decode + MXFP8 q0, native_ops.dsv4_fused_router_route) and Sm12xW4a8DecodeState.run skips
# its two route kernels. Above it the per-token q_out scatter from one SM costs more than the route kernels
# (+0.5 us/layer at M8).
_DSV4_FUSED_ROUTER_ROUTE_MAX_M = 2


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
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=dtype), requires_grad=False
        )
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            # An empty attention-DP peer still joins expert communication, but
            # the router's cuBLAS fallback does not accept an empty GEMM.
            return hidden_states.new_empty((0, self.weight.shape[0]), dtype=torch.float32)
        return torch.ops.trtllm.dsv3_router_gemm_op(
            hidden_states, self.weight.t(), bias=None, out_dtype=torch.float32
        )

    def _fused_router_counter_buffer(self) -> Optional[torch.Tensor]:
        counter = getattr(self, "_fused_router_counter", None)
        if counter is None or counter.device != self.weight.device:
            if torch.cuda.is_current_stream_capturing() or self.weight.device.type != "cuda":
                return None
            counter = torch.zeros(1, dtype=torch.int32, device=self.weight.device)
            self._fused_router_counter = counter
        return counter

    def k1_fold_supported(self, num_tokens: int) -> bool:
        """fused_forward can take a K1 fold (k1_fold=) for this many tokens."""
        return (
            not self.is_hashed
            and self.top_k == 6
            and 1 <= num_tokens <= 4
            and hasattr(native_ops, "dsv4_fused_router_k1fold")
            and hasattr(native_ops, "dsv4_fused_router_route_k1fold")
            and tuple(self.weight.shape) == (384, 5120)
            and self.weight.dtype == torch.bfloat16
            and self.e_score_correction_bias is not None
            and self.e_score_correction_bias.dtype == torch.float32
        )

    def fused_forward(
        self, hidden_states: torch.Tensor, decode_state=None, k1_fold=None
    ) -> Optional[torch.Tensor]:
        """See _fused_forward. ``k1_fold`` (mhc_lagged_split.K1FoldPending of exactly ``hidden_states``): the
        launch also computes hidden_states (the hc_ffn K1, bitwise) after its PDL wait and writes it; when the
        call does not qualify, K1 runs first (materialize) and the call proceeds as without it."""
        if k1_fold is not None and not (
            k1_fold.out is hidden_states
            and hidden_states.dim() == 2
            and self.k1_fold_supported(hidden_states.shape[0])
        ):
            k1_fold.materialize()
            k1_fold = None
        logits = self._fused_forward(hidden_states, decode_state, k1_fold)
        if logits is None and k1_fold is not None:
            k1_fold.materialize()
        return logits

    def _fused_forward(
        self, hidden_states: torch.Tensor, decode_state=None, k1_fold=None
    ) -> Optional[torch.Tensor]:
        """Decode router GEMV + top-6 gate in one launch (native_ops.dsv4_fused_router, 1..8 tokens).

        Returns the logits (bitwise forward()'s) and hands their routing (bitwise gate_forward's) to the routing
        method, whose next apply() of exactly this tensor returns it without a gate launch. None when the call
        does not qualify (hashed gate, other shapes, more than 8 tokens); the caller then uses forward().
        ``decode_state``: the Sm12xW4a8DecodeState whose run() takes these tokens next. At M <=
        _DSV4_FUSED_ROUTER_ROUTE_MAX_M the launch also writes its route (dsv4_fused_router_route) and stashes it
        on the state, whose next run() of exactly (hidden_states, ids, weights) skips route().
        """
        if (
            self.is_hashed
            or self.top_k != 6
            or not hasattr(native_ops, "dsv4_fused_router")
            or hidden_states.dim() != 2
            or not 1 <= hidden_states.shape[0] <= 8
            or hidden_states.shape[1] != 5120
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda
            or not hidden_states.is_contiguous()
            or tuple(self.weight.shape) != (384, 5120)
            or self.weight.dtype != torch.bfloat16
            or self.e_score_correction_bias is None
            or self.e_score_correction_bias.dtype != torch.float32
        ):
            return None
        counter = self._fused_router_counter_buffer()
        if counter is None:
            return None
        pre = None
        if (
            decode_state is not None
            and hidden_states.shape[0] <= _DSV4_FUSED_ROUTER_ROUTE_MAX_M
            and hasattr(native_ops, "dsv4_fused_router_route")
        ):
            pre = decode_state.preroute_buffers(hidden_states, self.top_k)
        if pre is not None:
            ws, buf = pre
            route_op = native_ops.dsv4_fused_router_route
            fold_args = ()
            if k1_fold is not None:
                route_op = native_ops.dsv4_fused_router_route_k1fold
                fold_args = k1_fold.fold_args()
            indices, weights, logits = route_op(
                hidden_states,
                *fold_args,
                self.weight,
                self.e_score_correction_bias,
                counter,
                float(self.routed_scaling_factor),
                int(decode_state.slot_start),
                int(decode_state.num_experts),
                ws.offsets,
                ws.token_map,
                ws.token_weights,
                ws.dst_rows,
                ws.scale_dst_rows,
                ws.q_out,
                ws.scale_out,
                buf,
            )
            decode_state.set_prerouted(hidden_states, indices, weights, ws, buf)
            self._routing_method.fused_routing = (logits, indices, weights)
            return logits
        router_op = native_ops.dsv4_fused_router
        fold_args = ()
        if k1_fold is not None:
            router_op = native_ops.dsv4_fused_router_k1fold
            fold_args = k1_fold.fold_args()
        indices, weights, logits = router_op(
            hidden_states,
            *fold_args,
            self.weight,
            self.e_score_correction_bias,
            counter,
            float(self.routed_scaling_factor),
        )
        self._routing_method.fused_routing = (logits, indices, weights)
        return logits

    def load_weights(self, weights: List[Dict]):
        assert len(weights) == 1

        self.weight.copy_(weights[0]["weight"][:])

        if self.is_hashed:
            self.tid2eid.copy_(weights[0]["tid2eid"][:].to(self.tid2eid.dtype))
        else:
            self.e_score_correction_bias.copy_(
                weights[0]["e_score_correction_bias"][:].to(self.e_score_correction_bias.dtype)
            )
            if self.e_score_correction_bias_vl is not None:
                self.e_score_correction_bias_vl.copy_(
                    weights[0]["e_score_correction_bias_vl"][:].to(
                        self.e_score_correction_bias_vl.dtype
                    )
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


# Shared-expert row split. When the shared expert's TP size is smaller than the
# MoE TP size (DSV4 TP4: gcd(2304/128, 4) = 2), several ranks hold the same
# column shard and, on main, all compute it for every row, each scaled by
# shared_tp_size / tp_size so the all-reduce counts it once. At M >= this
# threshold (eager prefill), the ranks sharing a column shard instead split
# the rows: each computes its own row range once, unscaled, and adds it into
# routed_output in place. Every row's shared output is still computed exactly
# once per column shard across the TP group. The threshold is 256: at M = 128
# (host-bound) the split measured ~1% slower on one rank, so those layers keep
# main's path; decode CUDA graphs (M <= 32) never reach it.
SHARED_ROW_SPLIT_MIN_TOKENS = 256

# Eager prefill fork/join of the shared expert. maybe_execute_in_parallel runs
# routed and shared serially on the calling stream whenever do_multi_stream()
# is False, which it always is in eager prefill. On the row-split path at
# M >= this threshold, DeepseekV4MoE.forward instead launches the routed MoE
# first on the calling stream and this rank's shared rows on the MoeShared aux
# stream (forked before the routed work), joining before the in-place slice
# add. Same kernels on the same inputs: output is bitwise unchanged. The
# global do_multi_stream() flag is NOT touched, so no other
# maybe_execute_in_parallel site changes. M < threshold (L20-39 at M=128 are
# host-bound) and decode CUDA graphs keep the serial / captured paths.
SHARED_OVERLAP_MIN_TOKENS = 1024


def shared_expert_row_split_layout(tp_rank: int, tp_size: int, shared_tp_size: int):
    """Return (parts, part_index, column_shard) of a TP rank.

    GatedMLP(overridden_tp_size=shared_tp_size) builds Mapping(tp=shared_tp_size,
    pp=tp_size // shared_tp_size, rank=r), whose tp_rank (the column shard) is
    r % shared_tp_size (mapping.py tp_rank) and whose pp_rank is
    r // shared_tp_size. ``parts`` ranks hold each column shard; the rank's
    index among them is its row-part index.
    """
    assert tp_size % shared_tp_size == 0
    parts = tp_size // shared_tp_size
    return parts, tp_rank // shared_tp_size, tp_rank % shared_tp_size


def shared_expert_row_range(num_rows: int, parts: int, part_index: int):
    """Rows [start, end) of part ``part_index`` of ``parts`` contiguous parts."""
    chunk = -(-num_rows // parts)
    start = min(num_rows, part_index * chunk)
    end = min(num_rows, start + chunk)
    return start, end


# Decode shared-expert block split (SM120, FP8 block scales). Under the same
# layout as the row split (``parts`` ranks hold each column shard, main scales
# each copy by 1/parts), a decode step (M <= 8, eager or CUDA graph) instead
# has the ranks of a shard split its 128-column intermediate blocks: part p
# computes blocks shared_expert_row_range(n_blocks, parts, p) of its half
# (DSV4 TP4: 9 blocks -> [0,5) and [5,9)) with a low-M GEMV kernel
# (modules/fp8_shared_decode.py), unscaled; the MoE all-reduce sums the parts,
# so every block is computed once per shard.
SHARED_DECODE_SPLIT_MAX_TOKENS = 8


class DeepseekV4MoE(nn.Module):
    # Set per instance in __init__; the default covers instances built without it.
    _per_layer_dynamic_eplb_enabled = False
    _shared_row_split_parts = 0
    _shared_row_split_index = 0
    # Decode block split: None = not decided yet (needs loaded weights), False = off,
    # else a dict with the kernel operands.
    _shared_decode_split = False
    # czie decode MoE (ops/moe/INTEGRATION.md): routed experts + router + shared-expert TP split for
    # 9 <= T <= 128 decode-sized calls (the c16 / c32 / c128 graphs). T <= 8 keeps the tuned c1..c8 path
    # (K1 fold, fused router + route, FlashInfer chain, block-split shared expert). Set by prepare_czie_decode.
    _CZIE_DECODE_MIN_T = 9
    _CZIE_DECODE_MAX_T = 128
    _czie = None
    # ops.linear's shared expert at M 9..128 (ops/linear/INTEGRATION.md call site 4), built eagerly.
    _linear_shared = None
    _linear_shared_built = False
    # L2 prefetch sites (ops/prefetch): the model's L2PrefetchSites and this layer's index, set at load.
    _l2pf = None
    _l2pf_layer = -1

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
        from tensorrt_llm._torch.distributed import AllReduce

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
            shared_model_config = copy.copy(model_config)
            shared_model_config.quant_config = gate_up_quant_config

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
        shared_tp_size, self.shared_output_scale = self._compute_shared_expert_tp_size(
            shared_expert_intermediate_size, block_size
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
        # kernel runs only in eager mode, which that load balancer requires.
        use_fused_fc12 = (
            self._shared_fc12_backend_supported(rebalance_backend)
            and is_sm_100f()
            and self._shared_fc12_quantization_supported(gate_up_quant_config, down_quant_config)
            and not model_config.use_cuda_graph
        )

        shared_mlp_cls = GatedMLP
        if use_fused_fc12:
            from tensorrt_llm._torch.modules.megamoe_shared_mlp import MegaMoESharedMLP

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
            use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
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

        self._setup_shared_row_split(shared_tp_size, layer_idx)
        self._setup_shared_decode_split()

        # Store config values for perfect routing.
        self.model_config = model_config
        self.dtype = dtype

    def _setup_shared_row_split(self, shared_tp_size: int, layer_idx: Optional[int]) -> None:
        """Enable the shared-expert row split (see SHARED_ROW_SPLIT_MIN_TOKENS)."""
        self._shared_row_split_parts = 0
        self._shared_row_split_index = 0
        if (
            self.shared_output_scale is None
            or self.use_dp
            or self.mapping.tp_size <= 1
            or self.mapping.pp_size != 1
            or self.mapping.cp_size != 1
            or self._per_layer_dynamic_eplb_enabled
            or type(self.shared_experts) is not GatedMLP
        ):
            return
        parts, index, column_shard = shared_expert_row_split_layout(
            self.mapping.tp_rank, self.mapping.tp_size, shared_tp_size
        )
        if parts < 2 or abs(self.shared_output_scale * parts - 1.0) > 1e-12:
            return
        # The column shard this rank's shared GatedMLP actually loaded must be
        # the one the layout assumes (GatedMLP's own self.mapping is the full
        # TP mapping, so read its Linear's overridden mapping instead).
        assert self.shared_experts.down_proj.tp_rank == column_shard, (
            self.shared_experts.down_proj.tp_rank,
            column_shard,
        )
        assert self.shared_experts.down_proj.tp_size == shared_tp_size
        assert 0 <= index < parts
        self._shared_row_split_parts = parts
        self._shared_row_split_index = index
        logger.info_once(
            f"DeepseekV4MoE shared-expert row split on: M >= {SHARED_ROW_SPLIT_MIN_TOKENS} "
            f"(eager, not capturing), tp_size {self.mapping.tp_size}, shared_tp_size "
            f"{shared_tp_size}; rank {self.mapping.rank} holds column shard {column_shard} "
            f"and computes row part {index} of {parts} (rank r: shard r % {shared_tp_size}, "
            f"part r // {shared_tp_size}); no {self.shared_output_scale} scale on that path",
            key="dsv4_shared_row_split_on",
        )

    def _use_shared_row_split(self, hidden_states, hidden_states_fp4, do_finalize) -> bool:
        return (
            self._shared_row_split_parts > 1
            and do_finalize
            and hidden_states_fp4 is None
            and hidden_states.dim() == 2
            and hidden_states.shape[0] >= SHARED_ROW_SPLIT_MIN_TOKENS
            and hidden_states.shape[0] > 0
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )

    def _use_shared_overlap(self, hidden_states, use_row_split: bool) -> bool:
        """Fork/join the row-split shared expert onto the aux stream (eager, M >= T)."""
        use = (
            use_row_split
            and getattr(self, "aux_stream", None) is not None
            and hidden_states.shape[0] >= SHARED_OVERLAP_MIN_TOKENS
            and not do_multi_stream()
        )
        if use:
            logger.info_once(
                f"DeepseekV4MoE shared-expert eager overlap on: M >= {SHARED_OVERLAP_MIN_TOKENS} "
                "(row-split path only, eager, not capturing): routed MoE on the calling "
                "stream, shared rows on the MoeShared aux stream, joined before the slice add",
                key="dsv4_shared_overlap_on",
            )
        return use

    def _run_routed_main_shared_aux(self, fn_routed, fn_shared):
        """Routed on the calling stream, shared on aux_stream; join before return.

        Launch order (i): the fork event is recorded first, the routed work is
        enqueued on the calling stream, then the shared work on aux_stream after
        it waits on the fork event. The calling stream waits on the shared event
        before anything reads shared_output. Unlike maybe_execute_in_parallel,
        this does not read or set the global do_multi_stream() flag.
        """
        fork_event = self.event_dict[EventType.Main]
        join_event = self.event_dict[EventType.MoeShared]
        fork_event.record()
        routed_output = fn_routed()
        with torch.cuda.stream(self.aux_stream):
            fork_event.wait()
            shared_output = fn_shared()
            join_event.record()
        if shared_output is not None:
            # Allocated in aux_stream order, read on the calling stream.
            shared_output.record_stream(torch.cuda.current_stream())
        join_event.wait()
        return routed_output, shared_output

    def _czie_backend(self):
        backend = getattr(self.experts, "backend", None)
        if backend is None or type(backend).__name__ != "TrtllmCutlassW4a8Mxfp4Mxfp8Impl":
            return None
        return backend

    def ensure_czie_weights_transformed(self) -> None:
        """Run the routed backend's and the shared expert's transform_weights now (each is idempotent and
        guarded by its own flag), so the czie preparation below reads the final weight / scale storage. The
        model's post_load_weights runs before its submodules' own post_load_weights in the loader's walk."""
        backend = self._czie_backend()
        if backend is not None:
            backend.transform_weights()
        se = self.shared_experts
        if type(se) is GatedMLP:
            for lin in (se.gate_up_proj, se.down_proj):
                if hasattr(lin, "transform_weights"):
                    lin.transform_weights()

    def prepare_czie_prefill(self, warm: bool = False) -> bool:
        """Routed-expert weight / scale views (no device memory: TRT-LLM's swizzled scales are read in place) +
        native TMA descriptors; eager, before the KV-cache budget and any capture (ops/moe/INTEGRATION_PREFILL.md).
        ``warm``: compile the prefill buckets."""
        if self.use_dp or torch.cuda.is_current_stream_capturing():
            return False
        czie_moe_weights.invalidate(getattr(self.experts, "backend", self.experts))
        ready = prepare_routed_moe_prefill(self.experts) is not None
        if ready and warm:
            warmup_routed_moe_prefill(self.experts)
        return ready

    def prepare_czie_decode(self, token_counts=(16, 32, 128)) -> None:
        """Eager, after load_weights, before KV sizing / warm-up / capture. token_counts: the CUDA-graph batch
        sizes this layer will be captured at, within [_CZIE_DECODE_MIN_T, _CZIE_DECODE_MAX_T]."""
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        from .ops.moe import decode as czdec
        from .ops.moe import weights as czw

        self._czie = None
        backend = self._czie_backend()
        se = self.shared_experts
        if (
            not is_sm_120f()
            or self.use_dp
            or self.mapping.tp_size != 4
            or backend is None
            or backend._fi_decode_layer_reason()
            or type(se) is not GatedMLP
            or not (se.gate_up_proj.has_fp8_block_scales and se.down_proj.has_fp8_block_scales)
            or self._per_layer_dynamic_eplb_enabled
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        limit = backend._fi_swiglu_limit()
        if limit is False:  # per-expert clamps differ
            return
        routed = czw.RoutedExpertWeights.from_module(backend, swiglu_limit=limit)
        if routed is None:
            return
        parts, index, shard = shared_expert_row_split_layout(
            self.mapping.tp_rank, self.mapping.tp_size, se.down_proj.tp_size
        )
        assert se.down_proj.tp_rank == shard, (se.down_proj.tp_rank, shard)
        shared = czw.SharedTPWeights.from_gated_mlp(
            se.gate_up_proj.weight,
            se.gate_up_proj.weight_scale,
            se.down_proj.weight,
            se.down_proj.weight_scale,
            part_index=index,
            parts=parts,
            swiglu_limit=se.swiglu_limit,
        )
        enable_pdl = bool(get_env_enable_pdl())
        gate = self.gate
        counts = [t for t in token_counts if self._CZIE_DECODE_MIN_T <= t <= self._CZIE_DECODE_MAX_T]
        czdec.warmup(
            routed,
            topk=self.top_k,
            token_counts=counts,
            enable_pdl=enable_pdl,
            gate_weight=None if gate.is_hashed else gate.weight,
            gate_bias=None if gate.is_hashed else gate.e_score_correction_bias,
            route_scale=float(gate.routed_scaling_factor),
            shared=shared,
        )
        self._czie = SimpleNamespace(routed=routed, shared=shared, enable_pdl=enable_pdl)

    def _czie_decode_partial(self, x, hidden_states_fp4, input_ids, do_finalize, image_mask):
        """This rank's FP32 routed + shared-slice partial of a czie-served decode-sized step, or None."""
        cz = self._czie
        if (
            cz is None
            or not do_finalize
            or hidden_states_fp4 is not None
            or image_mask is not None
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not self._CZIE_DECODE_MIN_T <= x.shape[0] <= self._CZIE_DECODE_MAX_T
            or getattr(self, "_k1_fold", None) is not None
            or torch.compiler.is_compiling()
        ):
            return None
        from .ops.moe import decode as czdec
        from .ops.moe import router as czr
        from .ops.moe import shared_tp as czs

        if czdec.available(x, self.top_k, cz.routed) is None or not czs.supported(x, cz.shared):
            return None
        gate, routing, r = self.gate, None, None
        if not gate.is_hashed:
            args = (x, gate.weight, gate.e_score_correction_bias, self.top_k, float(gate.routed_scaling_factor))
            r = czr.gate_route(*args, e0=cz.routed.e0, n_local=cz.routed.num_local, enable_pdl=cz.enable_pdl)
            if r is not None:
                weights, ids, routing = r
            else:
                r = czr.gate_bf16(*args, enable_pdl=cz.enable_pdl)
                if r is not None:
                    weights, ids = r
        if r is None:  # hashed layer / unsupported router shape: TensorRT-LLM's routing
            ids, weights = gate.routing_method.apply(gate(x), input_ids)
        if self._l2pf is not None:
            self._l2pf.note_routing(self._l2pf_layer, ids)

        def _routed():
            return czdec.routed_moe_decode(
                x, ids, weights, cz.routed, enable_pdl=cz.enable_pdl, routing=routing
            )

        def _shared():
            return czs.shared_tp_partial(x, cz.shared)

        y, part = maybe_execute_in_parallel(
            _routed,
            _shared,
            self.event_dict[EventType.Main],
            self.event_dict[EventType.MoeShared],
            self.aux_stream,
        )
        assert y is not None and part is not None  # available() / supported() were checked above
        # The engine's ``y += part``: one FP32 add of this rank's shared-expert slice (czie branch 174).
        return y.add_(part)

    def _linear_shared_expert(self):
        """ops.linear's M 9..128 shared expert (unscaled output), built eagerly on first use."""
        if not self._linear_shared_built and not torch.cuda.is_current_stream_capturing():
            from .ops.linear.api import build_shared_expert

            ok = (
                is_sm_120f()
                and not self.use_dp
                and type(self.shared_experts) is GatedMLP
                and not self._per_layer_dynamic_eplb_enabled
            )
            self._linear_shared = build_shared_expert(self.shared_experts) if ok else None
            self._linear_shared_built = True
        return self._linear_shared

    def _l2pf_site_m(self) -> None:
        if self._l2pf is not None:
            self._l2pf.site_m(self._l2pf_layer)

    def _setup_shared_decode_split(self) -> None:
        """Gate the decode shared-expert block split (see SHARED_DECODE_SPLIT_MAX_TOKENS).

        Leaves None when the layout qualifies; the weight checks and kernel operands
        are settled by _prepare_shared_decode_split on the first eager call."""
        self._shared_decode_split = False
        se = self.shared_experts
        if (
            not is_sm_120f()
            or self.shared_output_scale is None
            or self.use_dp
            or self.mapping.tp_size <= 1
            or self.mapping.pp_size != 1
            or self.mapping.cp_size != 1
            or self._per_layer_dynamic_eplb_enabled
            or type(se) is not GatedMLP
            or se.split_gate_up
            or se.activation is not torch.nn.functional.silu
            or not se._is_plain_swiglu()
        ):
            return
        parts, _index, _shard = shared_expert_row_split_layout(
            self.mapping.tp_rank, self.mapping.tp_size, se.down_proj.tp_size
        )
        if parts != 2 or abs(self.shared_output_scale * parts - 1.0) > 1e-12:
            return
        self._shared_decode_split = None

    def _prepare_shared_decode_split(self) -> bool:
        """Settle the block split once the weights are loaded (eager, not capturing)."""
        from .ops import fp8_shared_decode

        se = self.shared_experts
        gu, dn = se.gate_up_proj, se.down_proj
        state = False
        try:
            ok = (
                gu.has_fp8_block_scales
                and dn.has_fp8_block_scales
                and gu.bias is None
                and dn.bias is None
                and gu.weight.dtype == torch.float8_e4m3fn
                and dn.weight.dtype == torch.float8_e4m3fn
                and gu.weight.is_contiguous()
                and dn.weight.is_contiguous()
            )
            if ok:
                two_i, hidden = gu.weight.shape
                n_out, inter = dn.weight.shape
                ok = (
                    two_i == 2 * inter
                    and n_out == hidden
                    and fp8_shared_decode.supported_shapes(hidden, inter)
                )
            if ok:
                parts, index, column_shard = shared_expert_row_split_layout(
                    self.mapping.tp_rank, self.mapping.tp_size, dn.tp_size
                )
                assert dn.tp_rank == column_shard, (dn.tp_rank, column_shard)
                b0, b1 = shared_expert_row_range(inter // 128, parts, index)
                state = {
                    "w1": gu.weight,
                    "s1": fp8_shared_decode.block_scale_table(gu.weight_scale, two_i, hidden),
                    "w2": dn.weight,
                    "s2": fp8_shared_decode.block_scale_table(dn.weight_scale, n_out, inter),
                    "range": torch.tensor([b0, b1], dtype=torch.int32, device=gu.weight.device),
                    "limit": se.swiglu_limit,
                }
                # Compile now, outside any CUDA-graph capture (M is not a
                # specialization key: one variant serves every M <= MAX_TOKENS).
                for m in (1, 2, SHARED_DECODE_SPLIT_MAX_TOKENS):
                    fp8_shared_decode.shared_decode_mlp(
                        torch.zeros(m, hidden, dtype=torch.bfloat16, device=gu.weight.device),
                        state["w1"],
                        state["s1"],
                        state["w2"],
                        state["s2"],
                        state["range"],
                        state["limit"],
                    )
                logger.info_once(
                    f"DeepseekV4MoE decode shared-expert block split on: M <= "
                    f"{SHARED_DECODE_SPLIT_MAX_TOKENS}, rank {self.mapping.rank} computes "
                    f"intermediate blocks [{b0}, {b1}) of column shard {column_shard} "
                    f"({inter // 128} blocks, part {index} of {parts}), unscaled",
                    key="dsv4_shared_decode_split_on",
                )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"DeepseekV4MoE decode shared-expert block split off: {e!r}")
            state = False
        self._shared_decode_split = state
        return state is not False

    def _use_shared_decode_split(self, hidden_states, hidden_states_fp4, do_finalize) -> bool:
        if self._shared_decode_split is False:
            return False
        if not (
            do_finalize
            and hidden_states_fp4 is None
            and hidden_states.dim() == 2
            and 0 < hidden_states.shape[0] <= SHARED_DECODE_SPLIT_MAX_TOKENS
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.stride(-1) == 1
            and not torch.compiler.is_compiling()
        ):
            return False
        if self._shared_decode_split is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            return self._prepare_shared_decode_split()
        return True

    def _shared_decode_split_output(self, hidden_states):
        from .ops.fp8_shared_decode import shared_decode_mlp

        st = self._shared_decode_split
        return shared_decode_mlp(
            hidden_states, st["w1"], st["s1"], st["w2"], st["s2"], st["range"], st["limit"]
        )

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

    def k1_fold_supported(self, num_tokens: int) -> bool:
        """Whether this MoE's decode fused router can take the hc_ffn boundary's K1 (K1 fold, 1..4 tokens)."""
        return (
            self.gate.k1_fold_supported(num_tokens)
            and not self.use_dp
            and not getattr(self, "_per_layer_dynamic_eplb_enabled", False)
        )

    def stash_k1_fold(self, pending) -> None:
        """The next forward() of exactly ``pending.out`` produces it through the fused router (K1 fold)."""
        self._k1_fold = pending

    def _take_k1_fold(self, hidden_states):
        pending = getattr(self, "_k1_fold", None)
        if pending is None:
            return None
        self._k1_fold = None
        if pending.out is not hidden_states:
            pending.materialize()
            return None
        return pending

    def _fi_decode_state_for(self, hidden_states, hidden_states_fp4, do_finalize):
        """The experts' SM12x FlashInfer decode state when its run() takes exactly ``hidden_states`` next (BF16
        decode, finalized, no communication, at most _DSV4_FUSED_ROUTER_ROUTE_MAX_M tokens), else None. A state
        whose stash is then not consumed (any other path) drops it at its next run(): the stash only matches
        the exact tensors it was made for."""
        if (
            hidden_states_fp4 is not None
            or not do_finalize
            or hidden_states.dim() != 2
            or hidden_states.shape[0] > _DSV4_FUSED_ROUTER_ROUTE_MAX_M
        ):
            return None
        experts = self.experts
        if getattr(experts, "comm", None) is not None:
            return None
        backend = getattr(experts, "backend", None)
        takes = getattr(backend, "_takes_fi_decode", None)
        if takes is None or not takes(hidden_states):
            return None
        return getattr(backend, "_fi_decode", None)

    def compute_routed_output(
        self,
        hidden_states,
        hidden_states_fp4,
        input_ids,
        all_rank_num_tokens,
        do_finalize,
        image_mask: Optional[torch.Tensor] = None,
        k1_fold=None,
    ):
        if k1_fold is not None and (self.use_dp or image_mask is not None):
            k1_fold.materialize()
            k1_fold = None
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

        router_logits = None
        if image_mask is None and not use_dp_padding:
            # Decode (1..8 tokens): router GEMV + gate in one launch; the routing method returns its routing.
            # At M <= _DSV4_FUSED_ROUTER_ROUTE_MAX_M it also writes the SM12x decode chain's route.
            router_logits = self.gate.fused_forward(
                hidden_states,
                decode_state=self._fi_decode_state_for(
                    hidden_states, hidden_states_fp4, do_finalize
                ),
                k1_fold=k1_fold,
            )
        elif k1_fold is not None:
            k1_fold.materialize()
        if router_logits is None:
            router_logits = self.gate(hidden_states)

        # When ENABLE_PERFECT_ROUTER=1, the FusedMoE backend swaps router_logits
        # for cached ideal logits inside its own forward (interface.py:
        # MoE.forward -> _maybe_get_perfect_router_logits), so we don't need to
        # do the substitution here. Replacing router_logits in this wrapper
        # would duplicate the work and use the wrong ep_rank/routing_method.

        routed_output = None
        if (
            hidden_states_fp4 is None
            and image_mask is None
            and not use_dp_padding
            and not self.use_dp
            and do_finalize
        ):
            # czie fp4_grouped_mx for T * top_k > 2048 (ops/moe/INTEGRATION_PREFILL.md); None -> CUTLASS below.
            routed_output = routed_moe_prefill(self.experts, hidden_states, router_logits, input_ids)
        if routed_output is None:
            routed_output = self.experts(
                hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states,
                router_logits,
                input_ids=input_ids,
                do_finalize=do_finalize,
                output_dtype=hidden_states.dtype,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=use_dp_padding,
                routing_aux=image_mask,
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
    ) -> torch.Tensor:
        if not do_finalize:
            assert not self.use_dp

        czie = self._czie_decode_partial(
            hidden_states, hidden_states_fp4, input_ids, do_finalize, image_mask
        )
        if czie is not None:
            # czie decode MoE: ``czie`` is this rank's FP32 routed + shared-slice partial.
            self._l2pf_site_m()
            return self._combine_partial(czie, final_all_reduce_params)

        # Eager prefill (M >= SHARED_ROW_SPLIT_MIN_TOKENS, never under CUDA-graph
        # capture): this rank computes the shared expert for its row part only,
        # unscaled, and adds it into routed_output below. Decode keeps main's path.
        use_row_split = self._use_shared_row_split(hidden_states, hidden_states_fp4, do_finalize)
        shared_row_start, shared_row_end = 0, hidden_states.shape[0]
        if use_row_split:
            shared_row_start, shared_row_end = shared_expert_row_range(
                hidden_states.shape[0], self._shared_row_split_parts, self._shared_row_split_index
            )
        # Decode (M <= 8): this rank computes its blocks of the column shard,
        # unscaled; the all-reduce below sums the shard's parts.
        use_decode_split = not use_row_split and self._use_shared_decode_split(
            hidden_states, hidden_states_fp4, do_finalize
        )
        # K1 fold: hidden_states is written by the routed path's fused router launch; the shared expert computes
        # its own copy (the same K1, bitwise) on its stream.
        k1_fold = self._take_k1_fold(hidden_states)
        if k1_fold is not None and (use_row_split or hidden_states_fp4 is not None):
            k1_fold.materialize()
            k1_fold = None

        def _compute_shared_output():
            if k1_fold is not None:
                shared_in = k1_fold.run_copy()
                if use_decode_split:
                    return self._shared_decode_split_output(shared_in)
                fast = self._linear_shared_expert() if shared_in.shape[0] > 8 else None
                shared_output = fast(shared_in) if fast is not None else None
                if shared_output is None:
                    shared_output = self.shared_experts(shared_in)
                if self.shared_output_scale is not None:
                    shared_output *= self.shared_output_scale
                return shared_output
            if use_decode_split:
                return self._shared_decode_split_output(hidden_states)
            if use_row_split:
                if shared_row_end <= shared_row_start:
                    return None
                rows = hidden_states[shared_row_start:shared_row_end]
                if not rows.is_contiguous():
                    rows = rows.contiguous()
                return self.shared_experts(rows)
            if hidden_states.shape[0] == 0:
                # Shared experts have no collectives and need no empty GEMMs.
                return torch.empty_like(hidden_states)
            # ops.linear at M 9..128 (unscaled, like GatedMLP); M <= 8 and FP4 input keep GatedMLP.
            fast = (
                self._linear_shared_expert()
                if hidden_states_fp4 is None and hidden_states.shape[0] > 8
                else None
            )
            shared_output = fast(hidden_states) if fast is not None else None
            if shared_output is None:
                shared_output = self.shared_experts(
                    hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states
                )
            if self.shared_output_scale is not None:
                shared_output *= self.shared_output_scale
            return shared_output

        def _compute_routed_output():
            routed_output = self.compute_routed_output(
                hidden_states,
                hidden_states_fp4,
                input_ids,
                all_rank_num_tokens,
                do_finalize,
                image_mask=image_mask,
                k1_fold=k1_fold,
            )
            return routed_output

        # NOTE: define compiled helpers at module scope to avoid defining decorators inside compiled frames

        # With per-layer dynamic EPLB, the route runs the shared experts after
        # MAIN has enqueued both HALO-Q and the TMA copy on the high-priority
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
        elif self._use_shared_overlap(hidden_states, use_row_split):
            routed_output, shared_output = self._run_routed_main_shared_aux(
                _compute_routed_output, _compute_shared_output
            )
        else:
            routed_output, shared_output = maybe_execute_in_parallel(
                _compute_routed_output,
                _compute_shared_output,
                self.event_dict[EventType.Main],
                self.event_dict[EventType.MoeShared],
                self.aux_stream,
            )

        if not do_finalize:
            return [shared_output, *routed_output]
        else:
            if use_row_split:
                if routed_output.dim() == 3:
                    # Not produced by the backends this path serves; keep it correct anyway.
                    full_shared = torch.zeros_like(hidden_states)
                    if shared_output is not None:
                        full_shared[shared_row_start:shared_row_end] = shared_output
                    final_hidden_states = moe_reduce_add_shared_output(routed_output, full_shared)
                else:
                    assert routed_output.size() == hidden_states.size(), "unmatched tensor shape"
                    # routed_output is a fresh tensor read only here (no attention DP,
                    # do_finalize): add this rank's shared rows into it in place.
                    final_hidden_states = routed_output
                    if shared_output is not None:
                        final_hidden_states[shared_row_start:shared_row_end] += shared_output
            elif routed_output.dim() == 3:
                assert shared_output.numel() * self.top_k == routed_output.numel(), (
                    "unmatched tensor shape"
                )
                final_hidden_states = moe_reduce_add_shared_output(routed_output, shared_output)
            else:
                assert shared_output.size() == routed_output.size(), "unmatched tensor shape"
                final_hidden_states = shared_output + routed_output

            self._l2pf_site_m()
            return self._combine_partial(final_hidden_states, final_all_reduce_params)

    def _combine_partial(self, partial, final_all_reduce_params):
        """The TP sum of this rank's MoE partial (BF16, or the czie decode path's FP32).

        Decode graphs at 9..128 rows: the IPC combine (ops/comm, ``"moe"``: an FP32 partial is rounded once to
        BF16 per rank and summed in FP32 rank order, czie branch 327). Otherwise, and whenever it returns None,
        TensorRT-LLM's all-reduce with ``final_all_reduce_params`` on the BF16 partial, as before."""
        p = final_all_reduce_params
        if self.use_dp or self.mapping.tp_size <= 1:
            return partial if partial.dtype != torch.float32 else self._partial_to_bf16(partial)
        reduced = None
        if partial.dim() == 2 and partial.shape[0] > 8 and (
            p is None or (p.enable_allreduce and p.fusion_op == AllReduceFusionOp.NONE)
        ):
            reduced = ipc_combine(partial, "moe")
        if reduced is not None:
            return reduced
        if partial.dtype == torch.float32:
            partial = self._partial_to_bf16(partial)
        return self.allreduce(partial, all_reduce_params=p)

    @staticmethod
    def _partial_to_bf16(partial):
        from .ops.moe.combine import partials_to_bf16

        out = partials_to_bf16(partial)
        return out if out is not None else partial.to(torch.bfloat16)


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
        defer_final_allreduce: bool = False,
    ) -> torch.Tensor:
        """``defer_final_allreduce`` (V4.1 eager prefill AR pipeline only): return the rank-local partial sum;
        the caller reduces it (mhc/ar_pipeline.py)."""
        if hidden_states_normalized and self.fusion_config.PRE_MOE_FUSION:
            raise ValueError("Pre-normalized MoE input cannot use pre-MoE allreduce fusion")
        if defer_final_allreduce and self.fusion_config.POST_MOE_FUSION:
            raise ValueError("A deferred MoE all-reduce cannot use post-MoE allreduce fusion")

        def _run_MoE(hidden_states, hidden_states_fp4, do_finalize, input_ids):
            return self.mlp(
                hidden_states,
                hidden_states_fp4,
                all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
                final_all_reduce_params=AllReduceParams(
                    enable_allreduce=not (
                        self.fusion_config.POST_MOE_FUSION
                        or self.mapping.tp_size == 1
                        or defer_final_allreduce
                    ),
                    # Per call: decode M <= 8 triggers early (idea 208); the 128-row tail-MoE
                    # replay and prefill keep the end trigger.
                    trigger_completion_at_end=_moe_ar_trigger_at_end(hidden_states.shape[0]),
                ),
                do_finalize=do_finalize,
                input_ids=input_ids,
                image_mask=image_mask,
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

        hidden_states = _run_MoE(
            hidden_states, hidden_states_fp4=None, input_ids=input_ids, do_finalize=do_finalize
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
    decoder_layer_cls = DeepseekV4DecoderLayer
    uses_hc_head = True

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
        aux_stream_list = [torch.cuda.Stream() for _ in range(6)]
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
            # V4.1's lagged mHC boundary split (coefficient half, decode); shared with no
            # other role.
            AuxStreamType.MhcCoeffs: aux_stream_list[5],
        }

        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            # One Triton gather launch (bitwise the masked F.embedding path) instead of 9 ATen launches;
            # its first data consumer is the fused mHC seed in forward.
            use_gather_kernel=True,
        )
        # Fused mHC stream seed: the gather kernel stores each embedding row hc_mult times
        # ([T, hc_mult, hidden], bitwise the unsqueeze(1).repeat seed) and, for V4.1, the one-hot
        # pre_mix in the same launch.
        self._hc_seed_fast = (
            self.embed_tokens.use_gather_kernel
            and self.embed_tokens.tp_size == 1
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
            self.engram_hash_provider = EngramHashProvider(engram_config)
            self.engram_layer_ids = engram_config.layer_ids
            # Store engram config and per-layer vocab sizes on the pretrained config so
            # DeepseekV4DecoderLayer can read them directly from model_config without extra params.
            config.engram_config = engram_config
            config.engram_vocab_sizes_by_layer = {
                layer_id: [
                    x
                    for y in self.engram_hash_provider.vocab_size_across_layers[layer_id]
                    for x in y
                ]
                for layer_id in engram_config.layer_ids
            }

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

        mapping = self.model_config.mapping
        hc_seed = None
        hc_seed_pre_mix = None
        if inputs_embeds is None:
            embed_weight = self.embed_tokens.weight
            if (
                self._hc_seed_fast
                and input_ids.is_cuda
                and input_ids.dim() == 1
                and embed_weight.dim() == 2
                and embed_weight.is_contiguous()
                and not (mapping.has_pp() and not mapping.is_first_pp_rank())
            ):
                hc_seed, hc_seed_pre_mix = embedding_gather_hc(
                    input_ids,
                    embed_weight,
                    self.hc_mult,
                    with_pre_mix=self._hc_seed_writes_pre_mix,
                )
                # A view of stream 0; until the seed below it is read only for shape/dtype/device.
                inputs_embeds = hc_seed[:, 0]
            else:
                inputs_embeds = self.embed_tokens(input_ids)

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
            for layer_id in self.engram_layer_ids:
                engram_mod = self.layers[layer_id].engram
                if engram_mod is not None:
                    # precompute() dispatches onto the engram stream internally and
                    # records sync_event; the main stream will wait on it before use.
                    engram_embeddings_cache[layer_id] = self._precompute_engram(
                        layer_id, hash_cache[layer_id], inputs_embeds.dtype, attn_metadata
                    )
                    engram_events[layer_id] = engram_mod.sync_event

        if mapping.has_pp() and not mapping.is_first_pp_rank():
            hidden_states = torch.empty(
                inputs_embeds.shape[0],
                self.hc_mult,
                inputs_embeds.shape[1],
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
        elif hc_seed is not None:
            hidden_states = hc_seed
        else:
            hidden_states = inputs_embeds
            hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)

        # ``hc_state`` carries the mHC pipeline state across layers. Layer 0
        # receives the initial residual tensor and bootstraps via
        # hc_attn.pre_mapping ("hc_pre"). Every later layer receives an
        # ``HCState``. In fused mode the state is "deferred" (prior layer's
        # hc_ffn.post_mapping is folded into this layer's hc_attn.fused_hc);
        # in unfused mode the state is "resolved" (residual already
        # post-mapped). After the last layer, a deferred state is closed with
        # a standalone hc_post; a resolved state feeds hc_head directly.
        if hc_seed_pre_mix is not None:
            hc_state = self._init_hc_state(hidden_states, pre_mix=hc_seed_pre_mix)
        else:
            hc_state = self._init_hc_state(hidden_states)

        replay_at, replay_plan = self._plan_bounded_replay(
            attn_metadata,
            # Conservative default: a caller that does not say assumes it wants
            # every row's hidden state, which rules bounded replay out.
            bool(kwargs.get("all_token_states_required", True)),
            requests=kwargs.get("context_requests"),
        )
        remote_tail_at = self._remote_tail_boundary(attn_metadata)

        engram_kv_cache: dict[int, torch.Tensor] = {}
        for idx, decoder_layer in enumerate(self.layers[: self.num_hidden_layers]):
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

            if engram_embeddings_cache is not None and spec_metadata is None:
                projected = self._precompute_engram_kv(idx, engram_embeddings_cache)
                if projected is not None:
                    layer_id, kv = projected
                    engram_kv_cache[layer_id] = kv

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
            **({"token_mask": token_mask} if token_mask is not None else {}),
        )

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
    ) -> tuple[int, torch.Tensor] | None:
        """Optionally launch a later layer's Engram projection before this layer."""
        return None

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

    # Whether the fused seed also writes the one-hot pre_mix (V4.1 consumes it; V4 has none).
    _hc_seed_writes_pre_mix = False

    def _init_hc_state(self, hidden_states: torch.Tensor, pre_mix: Optional[torch.Tensor] = None):
        """Seed the inter-layer mHC state from the ``[N, mult, hidden]`` stream.

        V4 hands layer 0 the raw tensor: its ``is_first_layer`` branch in
        ``_entry_boundary`` bootstraps the stream with a plain ``pre_mapping``,
        and there is no lagged coefficient to carry in. Overridden by V4.1,
        which must supply an identity ``pre_mix`` because *every* one of its
        sublayers collapses with a ``pre`` computed by its predecessor.
        ``pre_mix`` (from the fused seed) is ignored here.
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


class DeepseekV4ForCausalLM(SpecDecOneEngineForCausalLM[DeepseekV4Model, PretrainedConfig]):
    # Subclass hooks, so a variant can swap the model / logits path without
    # duplicating the CP-remap, quant-normalization and MTP wiring in __init__.
    model_cls = DeepseekV4Model
    logits_processor_cls = DeepseekV4LogitsProcessor
    weight_loader_cls = DeepseekV4WeightLoader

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
            self.model_nextn = model_config.spec_config.num_nextn_predict_layers
            ckpt_nextn = self.config.num_nextn_predict_layers
            self.num_hidden_layers = self.config.num_hidden_layers
            assert ckpt_nextn > 0, "There is not MTP modules in the checkpoint."
            if ckpt_nextn == 1 and not model_config.spec_config.use_mtp_vanilla:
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

    def load_weights(self, weights: Dict):
        weight_loader = self.weight_loader_cls(self)
        weight_loader.load_weights(weights)

    def _post_load_decoder_layers(self) -> nn.ModuleList:
        return self.model.layers[: self.config.num_hidden_layers]

    def post_load_weights(self):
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
