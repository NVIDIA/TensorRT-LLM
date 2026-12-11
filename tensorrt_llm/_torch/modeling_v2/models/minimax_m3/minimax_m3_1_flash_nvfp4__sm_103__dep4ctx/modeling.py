# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MiniMax-M3.1-Flash text language model for the sm_103 dep4ctx context worker.

Sixty layers of sparse attention (MiniMax index-K block selector + sparse GQA over an NVFP4 KV cache and an NVFP4
index-K cache) and MoE (top-4 of 128 routed experts on the MegaMoE CuTe DSL backend with EP4, plus one shared expert,
sigmoid routing with bias, `swigluoai` activation). Q/K are per-head Gemma-RMSNormed before partial RoPE.

The worker runs attention DP over 4 ranks: each rank runs attention, norms, the dense MLPs and the shared expert at
full width on its own requests, and the routed experts exchange tokens inside the MegaMoE launch. No layer boundary
reduces across ranks. Steps that fit a piecewise prefill CUDA graph run compiled; every other step runs eagerly, and
the row-count-selected paths below act on eager steps only:

* the layer-boundary add + RMSNorm writes the next MXFP8 GEMM's input (rows 1..16384);
* the pre-MoE add + RMSNorm writes the routed experts' NVFP4 input and the router's replicated input (rows 1..256);
* the NVFP4 QKV + indexer producer runs its token-centric kernel (rows >= 1024);
* the sparse prefill combine writes o_proj's MXFP8 input (rows >= 12288);
* the shared expert runs on a second stream beside the routed experts (rows >= 2048);
* the router reads its input without the replicated copy (rows 8625..16384).
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, List, Literal, Optional, Tuple
from typing import Mapping as TMapping

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    PositionalEmbeddingParams,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._native import namespace_of
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.index_k_producer import (
    index_k_producer_cache as _index_k_producer_cache,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.index_k_producer import (
    pack_nvfp4_index_k as _pack_nvfp4_index_k,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_prefill import (
    _aligned_nvfp4_dequant_scales,
)
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.models.checkpoints.hf.minimaxm3_weight_mapper import (
    MINIMAX_M3_PARAMS_MAP,
    MiniMaxM3HfWeightMapper,
)
from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import (
    convert_compressed_tensors_nvfp4_weights,
)
from tensorrt_llm._torch.models.modeling_minimaxm3_vl import split_multimodal_weights
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, ModelConfig, filter_weights
from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import (
    Linear,
    TensorParallelMode,
    WeightMode,
    WeightsLoadingConfig,
    load_weight_shard,
)
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.modules.multi_stream_utils import (
    do_multi_stream,
    maybe_execute_in_parallel,
    with_multi_stream,
)
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.moe.fused_moe import (
    MiniMaxM3MoeRoutingMethod,
    SwigluBiasActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.utils import (
    AuxStreamType,
    EventType,
    get_model_extra_attrs,
    is_torch_compiling,
)
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

from .. import runtime_hooks_compat
from . import megamoe as _megamoe
from . import msa_ctx as _msa_ctx
from .mxfp8_linear import Dep4ctxMXFP8LinearMethod, install, tune_small_m
from .ops import ctx_insert as _ctx_insert
from .ops import lmhead as _lmhead
from .ops import norm_mxfp8 as _norm_mxfp8
from .ops import norm_nvfp4 as _norm_nvfp4
from .ops import norm_rep3 as _norm_rep3
from .ops.router_split import router_split_applies, router_split_logits

# This module's torch namespace (namespace_of): its Python custom ops register there.
_NS = namespace_of(__name__)

# The GPU this target is written for (GB300).
_SM = (10, 3)

# Eager steps of at most this many rows on a rank (an attention-DP rank whose share of a step is small while another
# rank's share keeps the step off the prefill graphs) take the decode-sized fused norms: the pre-MoE norm writes the
# routed experts' NVFP4 input and the router's replicated input, the boundary norm writes the next MXFP8 GEMM's input.
_SMALL_ROWS = 256
# Eager steps of _SMALL_ROWS + 1 .. _PREFILL_NORM_MAX_ROWS rows take the prefill form of the boundary norm: the fused
# add + RMSNorm writes the next layer's MXFP8 QKV input (the context max_num_tokens).
_PREFILL_NORM_MAX_ROWS = 16384
# Eager steps of at least this many rows run the MoE shared expert on the MoeShared stream beside the routed experts.
_SHARED_STREAM_MIN_ROWS = 2048


class MiniMaxM3QKVIndexerLinear(Linear):
    """Five-way MiniMax-M3 projection with vLLM-compatible TP sharding.

    Each rank emits `[Q | K | V | index-Q | index-K]`. Q follows normal
    attention head sharding, K/V/index-Q follow KV-head sharding (including
    replication when TP exceeds the KV-head count), and the single index-K
    head is replicated. The underlying :class:`Linear` remains the standard
    quantized implementation; only checkpoint packing is model-specific.
    """

    _SHARD_NAMES = ("q", "k", "v", "index_q", "index_k")

    def __init__(
        self,
        *,
        hidden_size: int,
        head_dim: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        total_num_index_heads: int,
        index_head_dim: int,
        dtype: torch.dtype,
        mapping: Mapping,
        quant_config: Optional[QuantConfig],
        skip_create_weights_in_init: bool,
        force_dynamic_quantization: bool,
        disable_deep_gemm: bool,
        use_custom_cublas_mm: bool,
        use_cute_dsl_bf16_gemm: bool,
        use_cute_dsl_blockscaling_mm: bool,
    ) -> None:
        if total_num_index_heads != total_num_kv_heads:
            raise ValueError(
                "MiniMax-M3 fused QKV+index projection requires index heads "
                f"({total_num_index_heads}) to equal KV heads ({total_num_kv_heads})."
            )
        if index_head_dim != head_dim:
            raise ValueError(
                "MiniMax-M3 fused QKV+index projection requires index_head_dim "
                f"({index_head_dim}) to equal head_dim ({head_dim})."
            )

        tp_size = int(mapping.tp_size)
        if total_num_heads % tp_size != 0:
            raise ValueError(f"Q heads ({total_num_heads}) must be divisible by TP ({tp_size}).")
        if total_num_kv_heads >= tp_size:
            if total_num_kv_heads % tp_size != 0:
                raise ValueError(
                    f"KV heads ({total_num_kv_heads}) must be divisible by TP ({tp_size})."
                )
            local_num_kv_heads = total_num_kv_heads // tp_size
        else:
            if tp_size % total_num_kv_heads != 0:
                raise ValueError(
                    f"TP ({tp_size}) must be divisible by KV heads "
                    f"({total_num_kv_heads}) for replication."
                )
            local_num_kv_heads = 1

        self.total_num_heads = int(total_num_heads)
        self.total_num_kv_heads = int(total_num_kv_heads)
        self.total_num_index_heads = int(total_num_index_heads)
        self.head_dim = int(head_dim)
        self.index_head_dim = int(index_head_dim)
        self.local_num_heads = total_num_heads // tp_size
        self.local_num_kv_heads = local_num_kv_heads
        self.local_num_index_heads = local_num_kv_heads
        self.local_output_sizes = (
            self.local_num_heads * head_dim,
            local_num_kv_heads * head_dim,
            local_num_kv_heads * head_dim,
            local_num_kv_heads * index_head_dim,
            index_head_dim,
        )
        local_out_features = sum(self.local_output_sizes)

        super().__init__(
            hidden_size,
            tp_size * local_out_features,
            bias=False,
            dtype=dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=quant_config,
            weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_QKV_LINEAR),
            reduce_output=False,
            skip_create_weights_in_init=skip_create_weights_in_init,
            force_dynamic_quantization=force_dynamic_quantization,
            disable_deep_gemm=disable_deep_gemm,
            use_custom_cublas_mm=use_custom_cublas_mm,
            use_cute_dsl_bf16_gemm=use_cute_dsl_bf16_gemm,
            use_cute_dsl_blockscaling_mm=use_cute_dsl_blockscaling_mm,
        )

    def _shard_geometry(self, shard_name: str) -> Tuple[int, int]:
        """Return effective (world size, rank) for one checkpoint shard."""
        if shard_name == "q":
            return self.tp_size, self.tp_rank
        if shard_name == "index_k":
            return 1, 0

        total_heads = (
            self.total_num_index_heads if shard_name == "index_q" else self.total_num_kv_heads
        )
        if self.tp_size <= total_heads:
            return self.tp_size, self.tp_rank
        replicas = self.tp_size // total_heads
        return total_heads, self.tp_rank // replicas

    def load_five_way_weights(self, shards: Dict[str, Dict]) -> None:
        """Load five checkpoint projections into this rank's packed MXFP8 matrix."""
        local_shards: Dict[str, Dict[str, torch.Tensor]] = {}
        for shard_name in self._SHARD_NAMES:
            shard = shards[shard_name]
            if "weight" not in shard:
                raise KeyError(f"Missing {shard_name} projection weight.")
            shard_world, shard_rank = self._shard_geometry(shard_name)
            local = {}
            for key in ("weight", "weight_scale_inv", "weight_scale", "bias"):
                if key in shard:
                    local[key] = load_weight_shard(
                        shard[key],
                        shard_world,
                        shard_rank,
                        TensorParallelMode.COLUMN,
                        device=torch.device("cuda"),
                    )
            local_shards[shard_name] = local

        combined: Dict[str, torch.Tensor] = {
            "weight": torch.cat(
                [local_shards[name]["weight"] for name in self._SHARD_NAMES], dim=0
            ).contiguous()
        }
        for key in ("weight_scale_inv", "weight_scale", "bias"):
            present = [key in local_shards[name] for name in self._SHARD_NAMES]
            if any(present):
                if not all(present):
                    raise KeyError(f"Incomplete {key} across fused QKV+index shards.")
                combined[key] = torch.cat(
                    [local_shards[name][key] for name in self._SHARD_NAMES], dim=0
                ).contiguous()

        # KV calibration is per tensor, independent of the TP row partition.
        for key in ("k_scale", "v_scale"):
            scales = [
                shards[name][key].reshape(()) for name in ("q", "k", "v") if key in shards[name]
            ]
            if scales:
                combined[key] = torch.stack(scales).amax()

        # The checkpoint tensors above are already rank-local and packed.
        # Temporarily select vanilla loading so Linear copies them without a
        # second TP split or the three-shard QKV loader.
        saved_tp_size = self.tp_size
        saved_tp_rank = self.tp_rank
        saved_tp_mode = self.tp_mode
        saved_loading_config = self.weights_loading_config
        try:
            self.tp_size = 1
            self.tp_rank = 0
            self.tp_mode = None
            self.weights_loading_config = WeightsLoadingConfig(weight_mode=WeightMode.VANILLA)
            self.load_weights([combined])
        finally:
            self.tp_size = saved_tp_size
            self.tp_rank = saved_tp_rank
            self.tp_mode = saved_tp_mode
            self.weights_loading_config = saved_loading_config


# ---------------------------------------------------------------------------
# Config normalization helpers
# ---------------------------------------------------------------------------


def is_minimax_m3_vl_config(pretrained_config: PretrainedConfig) -> bool:
    """Return True if `pretrained_config` is a MiniMax-M3 VL config."""
    model_type = getattr(pretrained_config, "model_type", None)
    if model_type == "minimax_m3_vl":
        return True
    if model_type == "minimax_m3":
        return False
    architectures = getattr(pretrained_config, "architectures", None) or []
    return any("ForConditionalGeneration" in a for a in architectures)


def _wrap_dict_as_config(d: Dict[str, Any]) -> PretrainedConfig:
    """Wrap a plain `dict` text_config as a `PretrainedConfig` instance.

    `AutoConfig.from_pretrained` on the M3 checkpoint returns the VL
    config, but the nested `text_config` arrives as a raw `dict`
    because the M3 `configuration_minimax_m3_vl.py` does not register a
    typed `text_config_class`. The rest of this module expects attribute
    access (`cfg.num_hidden_layers`), so we materialise a
    `PretrainedConfig` and copy every key onto it.
    """
    out = PretrainedConfig()
    for k, v in d.items():
        setattr(out, k, v)
    return out


def get_text_config(pretrained_config: PretrainedConfig) -> PretrainedConfig:
    """Extract the language-model text config from a possibly-VL config.

    Returns the text config unchanged when `pretrained_config` is
    already a text config; raises if a VL config is missing
    `text_config`. When the VL wrapper stores `text_config` as a
    plain `dict` (the M3 checkpoint case), it is materialised into a
    `PretrainedConfig` so downstream attribute access works.
    """
    if not is_minimax_m3_vl_config(pretrained_config):
        return pretrained_config
    text_config = getattr(pretrained_config, "text_config", None)
    if text_config is None:
        raise ValueError(
            "MiniMax-M3 VL config has no `text_config`; expected the text "
            "language model under config.text_config"
        )
    if isinstance(text_config, dict):
        text_config = _wrap_dict_as_config(text_config)
    # Propagate fields that some loaders expect on the text config.
    if (
        getattr(text_config, "torch_dtype", None) is None
        and getattr(pretrained_config, "torch_dtype", None) is not None
    ):
        text_config.torch_dtype = pretrained_config.torch_dtype
    if (
        getattr(text_config, "tie_word_embeddings", None) is None
        and getattr(pretrained_config, "tie_word_embeddings", None) is not None
    ):
        text_config.tie_word_embeddings = pretrained_config.tie_word_embeddings
    return text_config


def get_text_model_config(
    model_config: "ModelConfig[PretrainedConfig]",
) -> "ModelConfig[PretrainedConfig]":
    """Return a `ModelConfig` whose pretrained_config is the M3 text config."""
    cfg = copy.deepcopy(model_config)
    text_cfg = get_text_config(cfg.pretrained_config)
    cfg = dataclasses.replace(cfg, pretrained_config=text_cfg)
    return cfg


def _nvfp4_cache_supports_fused_write(
    data: torch.Tensor, scales: torch.Tensor, num_heads: int
) -> bool:
    """Reject invalid HND pools; select fusion only for its packed layout."""
    if (
        data.dim() != 5
        or scales.dim() != 5
        or data.shape[0] <= 0
        or data.shape[0] != scales.shape[0]
        or tuple(data.shape[1:]) != (2, num_heads, 128, 64)
        or tuple(scales.shape[1:]) != (2, num_heads, 128, 8)
        or data.dtype not in (torch.int8, torch.uint8)
        or scales.dtype != torch.uint8
    ):
        raise ValueError("MiniMax-M3 NVFP4 data and scale caches must have matching HND geometry")
    for cache in (data, scales):
        if (
            cache.stride(4) != 1
            or cache.stride(3) != cache.shape[4]
            or cache.stride(2) < 128 * cache.stride(3)
            or cache.stride(1) < num_heads * cache.stride(2)
            or cache.stride(0) < 2 * cache.stride(1)
        ):
            raise ValueError(
                "MiniMax-M3 NVFP4 cache rows must be packed and heads/planes/pages must not overlap"
            )
    if scales.stride(2) != 128 * 8:
        # The MSA consumer, including the separate-producer path, requires
        # each head's scale block to follow the preceding head immediately.
        raise ValueError("MiniMax-M3 NVFP4 MSA scale cache must have packed head blocks")
    # Separate cache writes can use padded head strides. The packed PCG
    # boundary requires fusion and reports an error when this returns False.
    return data.stride(2) == 128 * 64 and data.stride(0) % 2 == 0 and data.stride(1) % 2 == 0


def _validate_sparse_attention_runtime_config(
    model_config: "ModelConfig[PretrainedConfig]",
) -> None:
    """Require the runtime backend that owns M3's metadata and index cache.

    Both dense and sparse M3 layers use that cache manager, independent of
    checkpoint precision or GPU architecture. Backend-specific constraints,
    such as MSA requiring SM100, are validated by the backend itself.
    """
    sparse_config = model_config.sparse_attention_config
    if sparse_config is None or sparse_config.algorithm != "minimax_m3":
        raise ValueError(
            "MiniMax-M3 requires sparse_attention_config.algorithm='minimax_m3' "
            "to create its KV-cache manager and prepare attn_metadata.minimax_m3. "
            "Set the following in the LLM API configuration:\n"
            "sparse_attention_config:\n  algorithm: minimax_m3"
        )
    implementation = sparse_config.implementation
    if implementation == "triton":
        logger.warning_once(
            "MiniMax-M3 is using implementation='triton'. "
            "Set sparse_attention_config.implementation='msa' to use the recommended "
            "MiniMax-M3 backend on SM100/SM103 GPUs.",
            key="minimax_m3_recommend_msa",
        )
    quant_config = model_config.quant_config
    if (
        quant_config is not None
        and quant_config.quant_mode is not None
        and quant_config.quant_mode.has_fp4_kv_cache()
        and implementation != "msa"
    ):
        raise ValueError(
            "MiniMax-M3 NVFP4 KV cache requires sparse_attention_config.implementation='msa'."
        )
    if getattr(sparse_config, "fuse_qkv_index_projection", False):
        if implementation != "msa":
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True requires the 'msa' implementation."
            )
        if getattr(sparse_config, "indexer_kv_dtype", None) not in ("fp8", "nvfp4"):
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True requires indexer_kv_dtype='fp8' or 'nvfp4'."
            )
        if (
            quant_config is None
            or quant_config.quant_mode is None
            or not (
                quant_config.quant_mode.has_fp8_kv_cache()
                or quant_config.quant_mode.has_fp4_kv_cache()
            )
        ):
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True requires an FP8 or NVFP4 main KV cache."
            )


def get_sparse_layer_ids(text_config: PretrainedConfig) -> Tuple[List[int], List[int]]:
    """Return `(dense_layer_ids, sparse_layer_ids)` for the M3 text model."""
    sparse_cfg = getattr(text_config, "sparse_attention_config", None)
    n_layers = int(text_config.num_hidden_layers)
    if sparse_cfg is None:
        return list(range(n_layers)), []
    if not sparse_cfg.get("use_sparse_attention", True):
        return list(range(n_layers)), []
    freq = sparse_cfg.get("sparse_attention_freq")
    if freq is None:
        return list(range(n_layers)), []
    if len(freq) != n_layers:
        raise ValueError(
            f"sparse_attention_freq length {len(freq)} does not match num_hidden_layers {n_layers}"
        )
    dense = [i for i, f in enumerate(freq) if int(f) == 0]
    sparse = [i for i, f in enumerate(freq) if int(f) != 0]
    return dense, sparse


def get_moe_layer_ids(text_config: PretrainedConfig) -> Tuple[List[int], List[int]]:
    """Return `(dense_mlp_layer_ids, moe_layer_ids)` for the M3 text model."""
    freq = getattr(text_config, "moe_layer_freq", None)
    n_layers = int(text_config.num_hidden_layers)
    if freq is None:
        return [], list(range(n_layers))
    if len(freq) != n_layers:
        raise ValueError(
            f"moe_layer_freq length {len(freq)} does not match num_hidden_layers {n_layers}"
        )
    dense = [i for i, f in enumerate(freq) if int(f) == 0]
    moe = [i for i, f in enumerate(freq) if int(f) != 0]
    return dense, moe


# Outside `language_model.*`: deferred multimodal branches.
_VL_PREFIXES = ("vision_tower.", "multi_modal_projector.", "patch_merge_mlp.")

# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _build_swiglu_oai_dense_mlp(
    model_config: "ModelConfig[PretrainedConfig]",
    intermediate_size: int,
    layer_idx: Optional[int] = None,
    *,
    is_shared_expert: bool = False,
) -> GatedMLP:
    """Build a dense MLP using the MiniMax-M3 `swigluoai` activation.

    Layers 0-2 use this with `dense_intermediate_size` (the
    `is_shared_expert=False` path); the MoE shared expert uses it
    with `shared_intermediate_size` and `is_shared_expert=True`.

    Under Attention DP (`mapping.enable_attention_dp=True`) each rank
    processes rank-local tokens independently. Sharding `gate_up_proj`
    (COLUMN) and `down_proj` (ROW) across the global TP group and then
    all-reducing `down_proj` would mix outputs across independent
    rank-local token sets, producing wrong results. We collapse TP to
    1 via `overridden_tp_size=1` so the MLP is replicated and operates
    purely rank-locally (no sharding, no allreduce on `down_proj`).

    For the MoE shared-expert path (`is_shared_expert=True`)
    `reduce_output` is forced `False` regardless of ADP: the routed
    branch is also constructed with `reduce_results=False` and the
    composition runs a single external AllReduce on
    `routed + shared`, matching the DeepSeekV3 / GLM convention.
    """
    config = model_config.pretrained_config
    swiglu_alpha = float(getattr(config, "swiglu_alpha", 1.702))
    swiglu_limit = float(getattr(config, "swiglu_limit", 7.0))
    enable_adp = model_config.mapping.enable_attention_dp
    # Shared experts inside the MoE block defer the cross-rank reduction
    # to the MoE's single external AllReduce. The dense MLP path (no
    # MoE composition) carries its own reduction unless ADP collapses
    # TP to 1.
    reduce_output = False if is_shared_expert else (not enable_adp)
    # SwiGLU-OAI is plain SwiGLU with an alpha gain and an (up + 1) offset, so
    # the fused silu_and_mul kernel runs it in one launch with an optional fp8
    # epilogue. Mirrors the routed-expert SwigluBias path; the math lives in
    # _minimax_m3_swiglu_oai.
    return GatedMLP(
        hidden_size=config.hidden_size,
        intermediate_size=intermediate_size,
        bias=False,
        activation=torch.nn.functional.silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=1.0,
        swiglu_limit=swiglu_limit,
        dtype=config.torch_dtype,
        config=model_config,
        overridden_tp_size=1 if enable_adp else None,
        reduce_output=reduce_output,
        is_shared_expert=is_shared_expert,
        layer_idx=layer_idx,
    )


ROUTER_BF16_SPLIT_TERMS = 3
"""int: BF16 terms the FP32 router weight is split into for the tensor-core router GEMM."""


def split_router_weight_bf16(
    weight: torch.Tensor, terms: int = ROUTER_BF16_SPLIT_TERMS
) -> torch.Tensor:
    """Split the FP32 router weight into BF16 terms laid side by side along K.

    `weight` [num_experts, hidden] FP32 becomes [num_experts, terms * hidden] BF16 with
    `weight ~= sum_t result[:, t * hidden:(t + 1) * hidden]`; each term is the BF16
    rounding of what the previous terms left over (three terms carry 24 mantissa bits). A
    BF16 activation `y` then gets FP32-grade logits from one tensor-core GEMM with FP32
    accumulation, `cat([y] * terms, -1) @ result.t()`, since BF16 x BF16 products are
    exact in FP32.
    """
    if weight.dim() != 2 or weight.dtype != torch.float32:
        raise ValueError("router weight must be a 2-D FP32 tensor")
    pieces = []
    remainder = weight
    for _ in range(terms):
        piece = remainder.to(torch.bfloat16)
        pieces.append(piece)
        remainder = remainder - piece.float()
    return torch.cat(pieces, dim=1).contiguous()


class MiniMaxM3Gate(nn.Module):
    """MiniMax-M3 router gate: float32 sigmoid scoring + per-expert bias correction.

    Owns the router projection `weight` and the per-expert `e_score_correction_bias`, matching the DeepSeekV3 /
    Laguna / Qwen3 gate convention.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        # Linear-style weight layout: `(out_features, in_features)` so the HF checkpoint's `gate.weight` (shape
        # `[num_experts, hidden_size]`) loads as-is.
        self.weight = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=torch.float32),
            requires_grad=False,
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty((num_experts,), dtype=torch.float32),
            requires_grad=False,
        )
        # `weight` as BF16 terms along K (split_router_weight_bf16) for the tensor-core GEMM on BF16 inputs; built
        # by `load_weights`, else None.
        self.register_buffer("split_weight", None, persistent=False)
        # The replicated router input the pre-MoE norm wrote for one eager call: (x, cat([x] * terms)), else None.
        self._offered_rep = None

    def offer_replicated_input(self, hidden_states: torch.Tensor, rep: torch.Tensor) -> None:
        """Hand the next forward on `hidden_states` its replicated input `cat([x] * terms, -1)`."""
        self._offered_rep = (hidden_states, rep)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP32 router logits `hidden_states @ weight.t()`.

        BF16 inputs with a split weight run one BF16 tensor-core GEMM over the replicated input and the BF16 terms of
        the weight, with FP32 accumulation and output; on the eager row counts where it is bitwise equal, the split
        router GEMM computes the product without materializing the replicated input. Otherwise the router runs in fp32
        through cublas_mm, which always computes with CUBLAS_COMPUTE_32F (F.linear follows torch's fp32 matmul
        precision, TF32 under TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, and flips near-tied top-k choices).
        """
        offered, self._offered_rep = self._offered_rep, None
        if self.split_weight is not None and hidden_states.dtype == torch.bfloat16:
            if not is_torch_compiling() and router_split_applies(
                hidden_states, self.split_weight, self.hidden_size
            ):
                return router_split_logits(hidden_states, self.split_weight, self.hidden_size)
            terms = self.split_weight.shape[1] // self.hidden_size
            rep = None
            if (
                not is_torch_compiling()
                and offered is not None
                and offered[0] is hidden_states
                and offered[1].shape[-1] == terms * self.hidden_size
            ):
                rep = offered[1]
            if rep is None:
                rep = torch.cat([hidden_states] * terms, dim=-1)
            return torch.ops.trtllm.cublas_mm(
                rep,
                self.split_weight.t(),
                bias=None,
                out_dtype=torch.float32,
            )
        return torch.ops.trtllm.cublas_mm(
            hidden_states.to(torch.float32).contiguous(),
            self.weight.t(),
            bias=None,
            out_dtype=torch.float32,
        )

    def load_weights(self, weights: List[Dict]):
        """Load the router weight and the e_score_correction_bias.

        The HF MiniMax-M3 checkpoint stores the bias at `block_sparse_moe.e_score_correction_bias` (sibling of
        `block_sparse_moe.gate.weight`), so :class:`MiniMaxM3ForCausalLM` rewrites it to
        `block_sparse_moe.gate.e_score_correction_bias` before the generic loader dispatches here. Both keys are
        tolerated as missing so callers can partial-load the gate.
        """
        assert len(weights) == 1
        w = weights[0]
        if "weight" in w:
            self.weight.copy_(w["weight"][:].to(self.weight.dtype))
            self.split_weight = split_router_weight_bf16(self.weight)
        if "e_score_correction_bias" in w:
            self.e_score_correction_bias.copy_(
                w["e_score_correction_bias"][:].to(self.e_score_correction_bias.dtype)
            )

    @property
    def routing_method(self) -> MiniMaxM3MoeRoutingMethod:
        # A callable, so routing always sees the latest parameter value.
        return MiniMaxM3MoeRoutingMethod(
            top_k=self.top_k,
            num_experts=self.num_experts,
            callable_e_score_correction_bias=lambda: self.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
        )


def _execute_in_parallel_ordered_free(fn0, fn1, event0, event1, aux_stream):
    """maybe_execute_in_parallel's two-stream branch without the record_stream of fn1's outputs.

    Same launches, streams and events. Safe because every use of `aux_stream` starts with `event0.wait()` on an
    event recorded on the calling stream after all earlier calling-stream work: a block of fn1's output freed on the
    host goes back to aux_stream's pool and can only be reused by aux work ordered after every calling-stream read
    enqueued before the free. Without the record, a layer's [rows, hidden] shared output (it becomes the layer output,
    freed a layer later) does not stay pending until the GPU reaches the host's free point, so a host running many
    layers ahead does not keep gigabytes of them outside the KV cache memory profile. Only for an aux stream no other
    code uses without that wait (the MoeShared stream).
    """
    event0.record()
    result0 = fn0()
    with torch.cuda.stream(aux_stream):
        event0.wait()
        result1 = fn1()
        event1.record()
    event1.wait()
    return result0, result1


class MiniMaxM3MoE(nn.Module):
    """M3 routed MoE block + shared expert.

    The routed experts use the `swigluoai` activation (`gate_clamped * sigmoid(alpha * gate_clamped) * (up_clamped
    + 1.0)` with `gate.clamp(max=limit)` and `up.clamp(-limit, limit)`) on the MegaMoE CuTe DSL backend, which
    exchanges the routed tokens over EP4 inside its launch and returns this rank's rows reduced; the shared expert is a
    rank-local dense MLP. Their sum is the block's output (attention DP: no cross-rank reduction).
    """

    @staticmethod
    def _get_experts_quant_config(model_config: "ModelConfig", layer_idx: int) -> QuantConfig:
        """Return the per-layer quant config for the routed experts.

        For MIXED_PRECISION checkpoints (MXFP8 base + NVFP4 experts), `ModelConfig._set_minimax_m3_moe_quant_config`
        pre-populates `quant_config_dict` with coarse entries keyed by `model.layers.N.block_sparse_moe.experts`;
        the global `quant_config` applies when no per-layer entry exists. An exclusion outranks both.
        """
        experts_name = f"model.layers.{layer_idx}.block_sparse_moe.experts"
        quant_config = model_config.quant_config
        if quant_config is not None and quant_config.is_module_excluded_from_quantization(
            experts_name
        ):
            return QuantConfig(kv_cache_quant_algo=quant_config.kv_cache_quant_algo)
        if getattr(model_config, "quant_config_dict", None) is None:
            return quant_config
        return model_config.quant_config_dict.get(experts_name, quant_config)

    def __init__(
        self,
        model_config: "ModelConfig[PretrainedConfig]",
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        layer_idx: Optional[int] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = float(getattr(config, "routed_scaling_factor", 1.0))
        self.mapping = model_config.mapping

        self.swiglu_alpha_value = float(getattr(config, "swiglu_alpha", 1.702))
        self.swiglu_beta_value = 1.0  # the `(up + 1)` offset
        self.swiglu_limit_value = float(getattr(config, "swiglu_limit", 7.0))
        self.moe_activation = SwigluBiasActivation(
            gate_sigmoid_scale=self.swiglu_alpha_value,
            linear_offset=self.swiglu_beta_value,
            clamp=self.swiglu_limit_value,
        )
        self.gate = MiniMaxM3Gate(
            hidden_size=self.hidden_dim,
            num_experts=self.num_experts,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        experts_quant_config = MiniMaxM3MoE._get_experts_quant_config(model_config, layer_idx)
        self.experts = create_moe(
            routing_method=self.gate.routing_method,
            num_experts=self.num_experts,
            aux_stream_dict=aux_stream_dict,
            reduce_results=False,
            model_config=model_config,
            layer_idx=layer_idx,
            override_quant_config=experts_quant_config,
            activation=self.moe_activation,
        )
        # The MegaMoE backend's settings for this worker (FP8 combine wire format, workspace primed at build).
        _megamoe.configure(self.experts)
        if getattr(getattr(self.experts, "backend", self.experts), "scheduler_kind", None) != (
            MoESchedulerKind.FUSED_COMM
        ):
            raise ValueError(
                "the MiniMax-M3.1 dep4ctx target runs the routed experts on the MegaMoE CuTe DSL backend "
                "(moe_config.backend MEGAMOE_CUTEDSL); got "
                f"{type(getattr(self.experts, 'backend', self.experts)).__name__}"
            )
        n_shared = int(getattr(config, "n_shared_experts", 0) or 0)
        if n_shared > 0:
            shared_intermediate = (
                int(getattr(config, "shared_intermediate_size", None) or config.intermediate_size)
                * n_shared
            )
            self.shared_experts = _build_swiglu_oai_dense_mlp(
                model_config=model_config,
                intermediate_size=shared_intermediate,
                layer_idx=layer_idx,
                is_shared_expert=True,
            )
        else:
            self.shared_experts = None
        self.aux_stream = aux_stream_dict[AuxStreamType.MoeShared]
        self.event_dict = {key: torch.cuda.Event() for key in [EventType.Main, EventType.MoeShared]}

    def _shared_stream_applies(self, hidden_states: torch.Tensor) -> bool:
        """Whether this call runs the shared expert on the second stream (an eager step of enough rows)."""
        return bool(
            self.shared_experts is not None
            and self.aux_stream is not None
            and hidden_states.dim() == 2
            and int(hidden_states.shape[0]) >= _SHARED_STREAM_MIN_ROWS
            and not do_multi_stream()
            and getattr(self.experts, "layer_load_balancer", None) is None
            and not is_torch_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        lora_params: Optional[dict] = None,
    ) -> torch.Tensor:
        all_rank_num_tokens = attn_metadata.all_rank_num_tokens

        def _compute_routed_output():
            router_logits = self.gate(hidden_states)
            return self.experts(
                hidden_states,
                router_logits,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=False,
                lora_params=lora_params,
            )

        def _compute_shared_output():
            return self.shared_experts(hidden_states, lora_params=lora_params)

        if self.shared_experts is None:
            return _compute_routed_output()
        if self._shared_stream_applies(hidden_states):
            logger.info_once(
                "[M3.1 dep4ctx] the MoE shared expert runs on the MoeShared stream beside the routed experts on eager "
                f"steps of >= {_SHARED_STREAM_MIN_ROWS} rows (outputs freed in stream order)",
                key="dep4ctx_shared_stream",
            )
            with with_multi_stream(True):
                routed_output, shared_output = _execute_in_parallel_ordered_free(
                    _compute_routed_output,
                    _compute_shared_output,
                    self.event_dict[EventType.Main],
                    self.event_dict[EventType.MoeShared],
                    self.aux_stream,
                )
        else:
            routed_output, shared_output = maybe_execute_in_parallel(
                _compute_routed_output,
                _compute_shared_output,
                self.event_dict[EventType.Main],
                self.event_dict[EventType.MoeShared],
                self.aux_stream,
                disable_on_compile=True,
            )
        # In-place add into `shared_output` (no temporary).
        return shared_output.add_(routed_output)


def _extract_minimax_m3_attention_extra_attrs(layer_idx: str):
    """Resolve runtime metadata and the registered MiniMax-M3 layer."""
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs is not set"

    metadata_ref = extra_attrs.get("attention_metadata")
    assert metadata_ref is not None, "Attention metadata is not set"
    metadata = metadata_ref()
    assert isinstance(metadata, AttentionMetadata), "Invalid MiniMax-M3 attention metadata"

    attn_layers = extra_attrs.get("attn_layers")
    assert attn_layers is not None, "Attention layer is not registered"
    attn_layer_ref = attn_layers.get(layer_idx)
    assert attn_layer_ref is not None, f"Cannot find attention layer for layer {layer_idx}"
    attn_layer = attn_layer_ref()
    assert isinstance(attn_layer, MiniMaxM3Attention), "Invalid MiniMax-M3 attention layer"
    return metadata, attn_layer


# The sparse prefill combine's MXFP8 copy of the attention output, for o_proj. The combine (msa_ctx) writes it beside
# its BF16 output on eager calls of at least msa_ctx.C1_MIN_ROWS rows and hands it to the layer's sink; o_proj takes it
# only when it is called with the very buffer the combine wrote (address and shape) in the same layer call.
_C1_STATE: Dict[str, Any] = {"pair": None}


def _c1_sink(out: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor) -> None:
    """The combine wrote (xq, xsf) = mxfp8_quantize(out, True) beside out: keep it for this layer's o_proj."""
    _C1_STATE["pair"] = (out.data_ptr(), tuple(out.shape), xq, xsf)


def _c1_offer(o_proj: Linear, o: torch.Tensor) -> None:
    """Hand o_proj the combine's MXFP8 copy of `o` (this layer's attention output buffer), if it wrote one."""
    pending, _C1_STATE["pair"] = _C1_STATE["pair"], None
    if pending is None:
        return
    ptr, shape, xq, xsf = pending
    if not (
        o.data_ptr() == ptr
        and tuple(o.shape) == shape
        and o.dim() == 2
        and o.is_contiguous()
        and o.dtype == torch.bfloat16
        and isinstance(getattr(o_proj, "quant_method", None), Dep4ctxMXFP8LinearMethod)
        and int(o.shape[1]) == int(o_proj.in_features)
    ):
        logger.warning_once(
            "[M3.1 dep4ctx] the sparse prefill combine's MXFP8 copy does not match o_proj's input "
            f"(shape {tuple(o.shape)} vs {shape}); o_proj quantizes",
            key="dep4ctx_c1_mismatch",
        )
        return
    Dep4ctxMXFP8LinearMethod.offer_quantized_input(o_proj, o, xq, xsf)
    logger.info_once(
        "[M3.1 dep4ctx] o_proj takes the sparse prefill combine's MXFP8 input "
        f"(first use: {o.shape[0]} rows, min rows {_msa_ctx.C1_MIN_ROWS})",
        key="dep4ctx_c1_engaged",
    )


# The five-way projection, the horizontal producer and the attention core inspect runtime shapes and cache layouts.
# Under torch.compile they run behind these opaque custom ops; their explicit mutable cache inputs keep the cache
# writes visible to the graph.
@torch.library.custom_op(
    f"{_NS}::m31_dep4ctx_sm103_fused_sparse_qkv_producer",
    mutates_args=("kv_cache", "index_k_cache", "kv_scale_cache"),
)
def minimax_m3_fused_sparse_qkv_producer(
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    kv_cache: torch.Tensor,
    index_k_cache: torch.Tensor,
    kv_scale_cache: Optional[torch.Tensor],
    out_cache_loc: torch.Tensor,
    layer_idx: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The five-way projection, norm, RoPE and NVFP4 cache insertion, as one op under compile."""
    attn_metadata, attn_layer = _extract_minimax_m3_attention_extra_attrs(layer_idx)
    packed = attn_layer.qkv_proj(hidden_states)
    return attn_layer._qkv_indexer_producer(
        packed,
        position_ids,
        attn_metadata,
        cache_tensors=(kv_cache, index_k_cache, kv_scale_cache, out_cache_loc),
    )


@minimax_m3_fused_sparse_qkv_producer.register_fake
def _minimax_m3_fused_sparse_qkv_producer_fake(
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    kv_cache: torch.Tensor,
    index_k_cache: torch.Tensor,
    kv_scale_cache: Optional[torch.Tensor],
    out_cache_loc: torch.Tensor,
    layer_idx: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP8 query shapes with the symbolic token dimension."""
    del position_ids
    _, attn_layer = _extract_minimax_m3_attention_extra_attrs(layer_idx)
    num_tokens = hidden_states.shape[0]
    return (
        hidden_states.new_empty((num_tokens, attn_layer.q_size), dtype=torch.float8_e4m3fn),
        hidden_states.new_empty((num_tokens, attn_layer.index_q_size), dtype=torch.float8_e4m3fn),
    )


def _dispatch_attention_over_live_tokens(
    attn_layer: "MiniMaxM3Attention",
    q: torch.Tensor,
    idx_q: torch.Tensor,
    attn_metadata: AttentionMetadata,
    output: torch.Tensor,
) -> None:
    """Run the attention core over the step's live tokens alone.

    A piecewise CUDA graph pads token-shaped inputs up to its capture bucket without adding requests to go with them,
    so q can outrun the rows the batch has; the pad comes off here. The pad rows of output are left as the buffer
    supplied them: nothing reads them for its own result.
    """
    num_tokens = int(attn_metadata.num_tokens)
    attn_layer._msa_attention_core(
        q[:num_tokens], idx_q[:num_tokens], attn_metadata, output[:num_tokens]
    )


@torch.library.custom_op(
    f"{_NS}::m31_dep4ctx_sm103_attn_custom_op_inplace", mutates_args=("output",)
)
def minimax_m3_attn_custom_op_inplace(
    q: torch.Tensor,
    idx_q: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> None:
    """The cache-dependent attention core behind the compile boundary (the live token count is a host value the
    compiled graph must not see)."""
    attn_metadata, attn_layer = _extract_minimax_m3_attention_extra_attrs(layer_idx)
    _dispatch_attention_over_live_tokens(attn_layer, q, idx_q, attn_metadata, output)


class MiniMaxM3Attention(Attention):
    """M3.1 sparse attention: the five-way MXFP8 projection, the NVFP4 horizontal producer, the MSA indexer and the
    NVFP4 sparse prefill (this target's MSA backend, msa_ctx).

    The projection emits [Q | K | V | index-Q | index-K]; the producer applies the per-head Gemma RMSNorm and partial
    RoPE, writes K/V into the NVFP4 main cache and index-K into the NVFP4 index-K cache, and returns FP8 Q and index-Q.
    """

    def __init__(
        self,
        *,
        model_config: "ModelConfig[PretrainedConfig]",
        layer_idx: Optional[int] = None,
        is_sparse_attention_layer: bool = False,
    ):
        config = model_config.pretrained_config
        self.pretrained_config = config
        if not is_sparse_attention_layer:
            raise ValueError(
                f"the MiniMax-M3.1 dep4ctx target runs sparse attention on every layer; layer {layer_idx} is dense"
            )
        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams.from_config(config),
            ),
            rope_fusion=False,  # partial RoPE; rotate only rotary_dim of head_dim
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
        )
        # This target's MSA backend in place of main's (msa_ctx).
        if not _msa_ctx.use_target_backend(self):
            raise RuntimeError(
                "the MiniMax-M3.1 dep4ctx target needs the family MSA backend (sparse_attention_config "
                "implementation 'msa' on an engine with RuntimeHooks.sparse_attention)"
            )

        if getattr(config, "qk_norm_type", "per_layer") != "per_head":
            raise ValueError("MiniMaxM3Attention only supports qk_norm_type='per_head'")
        self.use_gemma_norm = bool(getattr(config, "use_gemma_norm", False))
        self.head_dim_value = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )
        self.attn_activation_dtype = config.torch_dtype

        quant_config = getattr(model_config, "quant_config", None)
        if not (
            quant_config is not None
            and quant_config.quant_mode is not None
            and quant_config.quant_mode.has_fp4_kv_cache()
        ):
            raise ValueError("the MiniMax-M3.1 dep4ctx target runs an NVFP4 main KV cache")
        sparse_runtime_cfg = getattr(model_config, "sparse_attention_config", None)
        if sparse_runtime_cfg is None or not getattr(
            sparse_runtime_cfg, "fuse_qkv_index_projection", False
        ):
            raise ValueError(
                "the MiniMax-M3.1 dep4ctx target runs the five-way projection (fuse_qkv_index_projection=True)"
            )
        if self.attn.indexer_kv_dtype != "nvfp4":
            raise ValueError(
                "the MiniMax-M3.1 dep4ctx target runs an NVFP4 index-K cache (indexer_kv_dtype='nvfp4'); got "
                f"{self.attn.indexer_kv_dtype!r}"
            )

        # Per-head Gemma RMSNorm: one set of weights shared across heads.
        self.q_norm = RMSNorm(
            hidden_size=self.head_dim_value,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=self.use_gemma_norm,
        )
        self.k_norm = RMSNorm(
            hidden_size=self.head_dim_value,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=self.use_gemma_norm,
        )
        self.is_sparse_attention_layer = True

        sparse_cfg = getattr(config, "sparse_attention_config", None) or {}
        total_num_index_heads = int(sparse_cfg.get("sparse_num_index_heads", 4))
        self.sparse_index_dim = int(sparse_cfg.get("sparse_index_dim", 128))
        old_qkv_proj = self.qkv_proj
        self.qkv_proj = MiniMaxM3QKVIndexerLinear(
            hidden_size=config.hidden_size,
            head_dim=self.head_dim,
            total_num_heads=config.num_attention_heads,
            total_num_kv_heads=config.num_key_value_heads,
            total_num_index_heads=total_num_index_heads,
            index_head_dim=self.sparse_index_dim,
            dtype=config.torch_dtype,
            mapping=old_qkv_proj.mapping,
            quant_config=old_qkv_proj.quant_config,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            force_dynamic_quantization=old_qkv_proj.force_dynamic_quantization,
            disable_deep_gemm=old_qkv_proj.disable_deep_gemm,
            use_custom_cublas_mm=old_qkv_proj.use_custom_cublas_mm,
            use_cute_dsl_bf16_gemm=old_qkv_proj.use_cute_dsl_bf16_gemm,
            use_cute_dsl_blockscaling_mm=old_qkv_proj.use_cute_dsl_blockscaling_mm,
        )
        self.sparse_num_index_heads = self.qkv_proj.local_num_index_heads
        self.index_q_size = self.sparse_num_index_heads * self.sparse_index_dim
        self.index_k_size = self.sparse_index_dim
        self.index_q_norm = RMSNorm(
            hidden_size=self.sparse_index_dim,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=self.use_gemma_norm,
        )
        self.index_k_norm = RMSNorm(
            hidden_size=self.sparse_index_dim,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=self.use_gemma_norm,
        )

    def _qkv_indexer_producer(
        self,
        packed: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        *,
        cache_tensors: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The NVFP4 QKV + indexer norm / RoPE / KV-insert producer over the packed five-way projection.

        Writes the new tokens' K/V (packed E2M1 + E4M3 SF16 scales) into the main cache and index-K into the
        layer's NVFP4 index-K pages, and returns FP8 Q and
        index-Q. Eager steps of at least ops.ctx_insert.MIN_TOKENS rows run the token-centric producer (one warp per
        token, same bytes); every other call runs the per-(token, head) producer.
        """
        rope = self.pos_embd_params.rope
        rotary_dim = int(rope.dim)
        if (
            packed.dtype != torch.bfloat16
            or position_ids is None
            or self.head_dim != 128
            or self.sparse_index_dim != 128
            or self.sparse_num_index_heads != self.num_key_value_heads
            or not self.use_gemma_norm
            or not self.pos_embd_params.is_neox
            or self.rotary_emb is None
            or rotary_dim != 64
        ):
            raise RuntimeError(
                f"MiniMax-M3.1 layer {self.layer_idx}: the NVFP4 index-K producer needs BF16 activations, position "
                "ids and the M3.1 head geometry (head_dim 128, index heads = KV heads, Gemma norms, NeoX RoPE over 64 "
                "dims); it is the only NVFP4 index-K writer"
            )
        norm_eps = self.q_norm.variance_epsilon
        kv_cache_manager = attn_metadata.kv_cache_manager
        if cache_tensors is None:
            buffers = kv_cache_manager.get_buffers(self.layer_idx, kv_layout="HND")
            index_k_cache = attn_metadata.msa_idx_k_cache(self.layer_idx)
            scale_buffers = kv_cache_manager.get_block_scale_buffers(
                self.layer_idx, kv_layout="HND"
            )
            out_cache_loc = attn_metadata.msa_out_cache_loc
        else:
            buffers, index_k_cache, scale_buffers, out_cache_loc = cache_tensors
        num_tokens = int(packed.shape[0])
        kv_quant_scale = getattr(self.qkv_proj, "inv_kv_scales", None)
        if (
            scale_buffers is None
            or not _nvfp4_cache_supports_fused_write(
                buffers, scale_buffers, self.num_key_value_heads
            )
            or kv_quant_scale is None
            or kv_quant_scale.dtype != torch.float32
            or kv_quant_scale.numel() < 3
            or not kv_quant_scale.is_contiguous()
            or out_cache_loc is None
            or out_cache_loc.dtype != torch.int32
            or not out_cache_loc.is_contiguous()
            or out_cache_loc.numel() < num_tokens
        ):
            raise RuntimeError(
                f"MiniMax-M3.1 layer {self.layer_idx}: the NVFP4 main cache, its scales or the step's cache slots "
                "are not in the layout the producer writes"
            )
        positions = position_ids.reshape(-1).contiguous().to(torch.int32)
        static_args = (
            self.num_heads,
            self.num_key_value_heads,
            self.sparse_num_index_heads,
            self.head_dim,
            rotary_dim,
            norm_eps,
            self.q_norm.weight,
            self.k_norm.weight,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            self.rotary_emb.rotary_cos_sin,
        )
        loc = out_cache_loc[:num_tokens]
        main_cache = buffers.view(torch.uint8)
        args = (
            packed.contiguous(),
            main_cache,
            scale_buffers,
            index_k_cache,
            loc,
            kv_quant_scale,
            static_args,
            positions,
        )
        if _ctx_insert.supports(*args):
            # The token-centric producer quantizes index-K to NVFP4 straight into the layer's pages, from the
            # BF16-rounded value (the recipe of every step on this worker).
            q, index_q = _ctx_insert.insert(*args)
            return q.flatten(1), index_q.flatten(1)
        # A cache layout outside the token-centric kernel's contract: the per-(token, head) producer writes E4M3
        # index-K into the cache manager's FP8 sink, and the layer's NVFP4 pages are packed from it.
        sink, nvfp4_index_cache = _index_k_producer_cache(kv_cache_manager, index_k_cache)
        q, index_q = torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
            packed.contiguous(),
            main_cache,
            scale_buffers,
            sink,
            loc,
            kv_quant_scale,
            *static_args,
            positions,
        )
        _pack_nvfp4_index_k(nvfp4_index_cache, sink, out_cache_loc, num_tokens)
        return q.flatten(1), index_q.flatten(1)

    def forward(
        self,
        position_ids: Optional[torch.IntTensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Projection + producer, the MSA indexer and sparse prefill, then o_proj.

        A compiled (piecewise-graph) step runs the projection and producer as one custom op inside the captured
        segment and the attention core behind the attention boundary. An eager step runs them inline; the combine may
        hand o_proj its MXFP8 input (_c1_offer).
        """
        if attn_metadata is None:
            raise RuntimeError(
                f"MiniMax-M3.1 sparse forward (layer {self.layer_idx}) requires attn_metadata"
            )
        if self.register_to_config and is_torch_compiling():
            # Metadata stages these zero-copy views before compilation; tracing the cache manager's native pointer
            # access is unsafe.
            kv_cache, index_k_cache, kv_scale_cache = attn_metadata.msa_layer_cache_tensors[
                self.layer_idx
            ]
            q, idx_q = minimax_m3_fused_sparse_qkv_producer(
                hidden_states,
                position_ids,
                kv_cache,
                index_k_cache,
                kv_scale_cache,
                attn_metadata.msa_out_cache_loc,
                self.layer_idx_str,
            )
            output = q.new_empty(
                (q.shape[0], self.num_heads * self.head_dim), dtype=self.attn_activation_dtype
            )
            minimax_m3_attn_custom_op_inplace(q, idx_q, self.layer_idx_str, output)
            return self.o_proj(output)
        packed = self.qkv_proj(hidden_states)
        q, idx_q = self._qkv_indexer_producer(packed, position_ids, attn_metadata)
        output = q.new_empty(
            (q.shape[0], self.num_heads * self.head_dim), dtype=self.attn_activation_dtype
        )
        # Only a pair this layer's combine writes may reach this layer's o_proj.
        _C1_STATE["pair"] = None
        _dispatch_attention_over_live_tokens(self, q, idx_q, attn_metadata, output)
        _c1_offer(self.o_proj, output)
        return self.o_proj(output)

    def _msa_attention_core(
        self,
        q: torch.Tensor,
        idx_q: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Select the top-k blocks and run the NVFP4 sparse prefill into `output`.

        The producer has already written both caches, so the indexer reads index-K from the cache
        (idx_k_prewritten) and the FMHA gets no K/V to write.
        """
        kv_scale_orig_quant = getattr(self.qkv_proj, "inv_kv_scales", None)
        kv_scale_quant_orig = getattr(self.qkv_proj, "kv_scales", None)
        if kv_scale_orig_quant is None or kv_scale_quant_orig is None:
            raise RuntimeError("MiniMax-M3 NVFP4 KV cache requires QKV quantization scales")
        kv_block_indexes = self.attn.run_indexer(idx_q, None, attn_metadata, idx_k_prewritten=True)
        forward_args = AttentionForwardArgs(
            output=output,
            sparse_backend_args=SparseBackendForwardArgs(topk_indices=kv_block_indexes),
        )
        forward_args.kv_scale_orig_quant = kv_scale_orig_quant
        forward_args.kv_scale_quant_orig = kv_scale_quant_orig
        self.attn.forward(q, None, None, attn_metadata, forward_args=forward_args)
        return output


def _plain_norm_ok(norm, hidden_states: torch.Tensor, residual: Optional[torch.Tensor]) -> bool:
    """Whether `norm` is a plain (weight * x) BF16 add + RMSNorm the fused norm kernels reproduce, on an eager call
    with contiguous 2-D BF16 rows. Dynamo is checked first (torch.compiler.is_compiling() is True while Dynamo traces;
    is_torch_compiling() is the per-forward dispatch flag), so no guard lands on the symbolic row count."""
    return (
        not torch.compiler.is_compiling()
        and not is_torch_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and isinstance(norm, RMSNorm)
        and not norm.use_gemma
        and not getattr(norm, "use_cuda_tile", False)
        and getattr(norm, "nvfp4_scale", None) is None
        and norm.weight.dtype == torch.bfloat16
        and residual is not None
        and hidden_states.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and residual.shape == hidden_states.shape
        and hidden_states.is_contiguous()
        and residual.is_contiguous()
    )


def _mxfp8_consumer_ok(consumer: Optional[Linear], hidden_states: torch.Tensor) -> bool:
    """Whether `consumer` is an MXFP8 linear of this target that takes an offered input of these rows' width."""
    return (
        consumer is not None
        and isinstance(getattr(consumer, "quant_method", None), Dep4ctxMXFP8LinearMethod)
        and consumer.quant_method.use_cutlass
        and hidden_states.shape[1] == consumer.in_features
    )


class MiniMaxM3DecoderLayer(DecoderLayer):
    """One M3.1 transformer block: sparse attention, then MoE (or a dense MLP).

    Under attention DP no boundary reduces across ranks: each boundary is the add + RMSNorm, which on eager steps also
    writes its consumer's quantized input (the boundary norms are plain norms; a Gemma checkpoint's (1 + weight) is
    folded into their stored weights at load time).
    """

    def __init__(
        self,
        model_config: "ModelConfig[PretrainedConfig]",
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.mapping = model_config.mapping

        _, sparse_layer_ids = get_sparse_layer_ids(config)
        self.self_attn = MiniMaxM3Attention(
            model_config=model_config,
            layer_idx=layer_idx,
            is_sparse_attention_layer=layer_idx in sparse_layer_ids,
        )

        _, moe_layer_ids = get_moe_layer_ids(config)
        if layer_idx in moe_layer_ids:
            self.block_sparse_moe = MiniMaxM3MoE(
                model_config=model_config,
                aux_stream_dict=aux_stream_dict,
                layer_idx=layer_idx,
            )
            self.mlp = None
        else:
            dense_intermediate = int(
                getattr(config, "dense_intermediate_size", config.intermediate_size)
            )
            self.mlp = _build_swiglu_oai_dense_mlp(
                model_config=model_config,
                intermediate_size=dense_intermediate,
                layer_idx=layer_idx,
            )
            self.block_sparse_moe = None

        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=False,
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=False,
        )
        # Wired by setup_aliases after weight load: the next layer's input_layernorm (or the final model norm for the
        # last layer), applied at this layer's output boundary, and the next layer's QKV projection it feeds.
        self.next_layer_layernorm: Optional[RMSNorm] = None
        self.next_layer_qkv_proj: Optional[Linear] = None

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor],
        spec_metadata: Optional[SpecMetadata] = None,
        lora_params: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        # Layer-0 prologue only: every later layer's input_layernorm ran as the previous layer's
        # next_layer_layernorm.
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            lora_params=lora_params,
            **kwargs,
        )
        # The previous layer may have offered a quantized input that this attention did not project (a compiled
        # step).
        Dep4ctxMXFP8LinearMethod.withdraw_quantized_input(self.self_attn.qkv_proj)
        if self.block_sparse_moe is not None:
            return self.forward_MoE(hidden_states, attn_metadata, residual, lora_params=lora_params)
        return self.forward_mlp(hidden_states, residual, lora_params=lora_params)

    def _router_gate(self, hidden_states: torch.Tensor) -> Optional[MiniMaxM3Gate]:
        """The router gate that will run cuBLAS on cat([x] * 3) for this x, or None."""
        moe = self.block_sparse_moe
        gate = getattr(moe, "gate", None)
        if not isinstance(gate, MiniMaxM3Gate) or gate.split_weight is None:
            return None
        if gate.split_weight.shape[1] != _norm_rep3.TERMS * gate.hidden_size:
            return None
        if hidden_states.dim() != 2 or hidden_states.shape[1] != gate.hidden_size:
            return None
        if router_split_applies(hidden_states, gate.split_weight, gate.hidden_size):
            return None  # the split router GEMM reads x directly there
        return gate

    def _small_rows(self, hidden_states: torch.Tensor) -> bool:
        return 0 < hidden_states.shape[0] <= _SMALL_ROWS

    def _offer_mxfp8_norm(
        self, norm: RMSNorm, consumer: Linear, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The fused add + RMSNorm (FlashInfer's norm bytes) that also writes `consumer`'s MXFP8 input (the bytes
        its own quantize would write), offered to it for these rows."""
        act_e4m3, act_sf = _norm_mxfp8.fused_add_rmsnorm_mxfp8(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            enable_pdl=get_env_enable_pdl(),
        )
        Dep4ctxMXFP8LinearMethod.offer_quantized_input(consumer, hidden_states, act_e4m3, act_sf)
        return hidden_states, residual

    def _pre_moe_nvfp4_norm(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The pre-MoE add + RMSNorm that also writes the MegaMoE routed experts' NVFP4 input (bitwise their own
        quantize_input), straight into the backend's staging buffers where it offers them, and the router's replicated
        input; offered keyed on this hidden_states tensor (any mismatch quantizes as stock). Eager steps of at most
        _SMALL_ROWS rows; None elsewhere."""
        experts = self.block_sparse_moe.experts
        backend = getattr(experts, "backend", None)
        norm = self.post_attention_layernorm
        scale = getattr(backend, "fc31_input_scale", None)
        if not (
            self._small_rows(hidden_states)
            and _plain_norm_ok(norm, hidden_states, residual)
            and _norm_nvfp4.available()
            and hasattr(backend, "solopt_offer_nvfp4_input")
            and isinstance(scale, torch.Tensor)
            and scale.dtype == torch.float32
            and scale.numel() == 1
            and scale.device == hidden_states.device
            and hidden_states.shape[1] == getattr(backend, "hidden_size", -1)
            and _norm_nvfp4.supports(hidden_states.shape[1])
        ):
            return None
        rows, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        gate = self._router_gate(hidden_states)
        out_q = out_s = None
        direct_dest = getattr(backend, "solopt_direct_activation_dest", None)
        moe_max_num_tokens = getattr(experts, "moe_max_num_tokens", None)
        if direct_dest is not None and moe_max_num_tokens:
            views = direct_dest(
                rows=rows,
                all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
                moe_max_num_tokens=int(moe_max_num_tokens),
                device=hidden_states.device,
                output_dtype=hidden_states.dtype,
            )
            if views is not None and _norm_nvfp4.output_views_ok(
                views[0], views[1], int(views[0].shape[0]), hidden
            ):
                out_q, out_s = views
        act_fp4, act_sf, rep = _norm_nvfp4.fused_add_rmsnorm_nvfp4(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            scale,
            rep3=gate is not None,
            out_q=out_q,
            out_s=out_s,
            enable_pdl=get_env_enable_pdl(),
        )
        if gate is not None:
            gate.offer_replicated_input(hidden_states, rep)
        backend.solopt_offer_nvfp4_input(hidden_states, act_fp4, act_sf)
        return hidden_states, residual

    def _apply_pre_feed_forward_norm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        consumer: Optional[Linear],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The add + RMSNorm between attention and the feed-forward. On eager steps of at most _SMALL_ROWS rows it also
        writes the router's replicated input (MoE layers) or the dense MLP's MXFP8 gate_up input."""
        norm = self.post_attention_layernorm
        if self._small_rows(hidden_states) and _plain_norm_ok(norm, hidden_states, residual):
            gate = self._router_gate(hidden_states) if self.block_sparse_moe is not None else None
            if gate is not None and _norm_rep3.available():
                rep = _norm_rep3.fused_add_rmsnorm_rep3(
                    hidden_states,
                    residual,
                    norm.weight,
                    norm.variance_epsilon,
                    enable_pdl=get_env_enable_pdl(),
                )
                gate.offer_replicated_input(hidden_states, rep)
                return hidden_states, residual
            if _norm_mxfp8.available() and _mxfp8_consumer_ok(consumer, hidden_states):
                return self._offer_mxfp8_norm(norm, consumer, hidden_states, residual)
        return norm(hidden_states, residual)

    def _apply_next_layer_layernorm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The next layer's input_layernorm at this layer's output boundary. On eager steps of 1.._PREFILL_NORM_MAX_ROWS
        rows feeding an MXFP8 QKV projection the fused add + RMSNorm also writes that projection's MXFP8 input. When
        next_layer_layernorm has not been wired the pair is returned unchanged (the model then applies the final norm).
        """
        norm = self.next_layer_layernorm
        if norm is None:
            return hidden_states, residual
        consumer = self.next_layer_qkv_proj
        if (
            0 < hidden_states.shape[0] <= _PREFILL_NORM_MAX_ROWS
            and _plain_norm_ok(norm, hidden_states, residual)
            and _norm_mxfp8.available()
            and _mxfp8_consumer_ok(consumer, hidden_states)
        ):
            if hidden_states.shape[0] > _SMALL_ROWS:
                logger.info_once(
                    "[M3.1 dep4ctx] the prefill layer-boundary add + RMSNorm writes the next QKV projection's MXFP8 "
                    f"input (first use: {hidden_states.shape[0]} rows)",
                    key="dep4ctx_prefill_boundary_norm",
                )
            return self._offer_mxfp8_norm(norm, consumer, hidden_states, residual)
        return norm(hidden_states, residual)

    def forward_MoE(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: torch.Tensor,
        lora_params: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fused = self._pre_moe_nvfp4_norm(hidden_states, attn_metadata, residual)
        if fused is not None:
            hidden_states, residual = fused
        else:
            hidden_states, residual = self._apply_pre_feed_forward_norm(
                hidden_states, residual, None
            )
        hidden_states = self.block_sparse_moe(hidden_states, attn_metadata, lora_params=lora_params)
        return self._apply_next_layer_layernorm(hidden_states, residual)

    def forward_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        lora_params: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = self._apply_pre_feed_forward_norm(
            hidden_states, residual, getattr(self.mlp, "gate_up_proj", None)
        )
        hidden_states = self.mlp(hidden_states, lora_params=lora_params)
        return self._apply_next_layer_layernorm(hidden_states, residual)


class MiniMaxM3Model(DecoderModel):
    """M3.1 text decoder model."""

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        _validate_sparse_attention_runtime_config(model_config)
        super().__init__(model_config)
        quant_config = model_config.quant_config
        if quant_config is None or (
            (not quant_config.quant_mode.has_fp8_kv_cache())
            and (not quant_config.quant_mode.has_fp4_kv_cache())
        ):
            model_config.pretrained_config.torch_dtype = torch.bfloat16
        config = model_config.pretrained_config
        self.vocab_size = config.vocab_size
        # Aux streams shared across layers: the MoE shared expert's, and the fused MoE's chunking overlap.
        self.aux_stream_dict = {
            AuxStreamType.Attention: torch.cuda.Stream(),
            AuxStreamType.MoeShared: torch.cuda.Stream(),
            AuxStreamType.MoeChunkingOverlap: torch.cuda.Stream(),
        }
        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            enable_torch_compile_for_embedding=model_config.enable_torch_compile_for_embedding,
        )
        self.layers = nn.ModuleList(
            [
                MiniMaxM3DecoderLayer(model_config, layer_idx, self.aux_stream_dict)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        # A plain (non-Gemma) RMSNorm: it is the last layer's next_layer_layernorm (see MiniMaxM3DecoderLayer).
        self.norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=False,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        residual = None
        for decoder_layer in self.layers:
            hidden_states, residual = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                residual=residual,
                spec_metadata=spec_metadata,
                **kwargs,
            )
        # setup_aliases chains the final norm into the last layer's boundary; a model that never ran it (a standalone
        # test) applies the final add + RMSNorm here.
        if self.layers[-1].next_layer_layernorm is None:
            hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


def _load_qkv_index_proj_weights(model: nn.Module, weights) -> List[str]:
    """Pack five checkpoint shards and return generic-loader module skips."""
    checkpoint_names = ("q_proj", "k_proj", "v_proj", "index_q_proj", "index_k_proj")
    shard_names = MiniMaxM3QKVIndexerLinear._SHARD_NAMES
    loaded_modules = []
    for name, module in model.named_modules():
        if not isinstance(module, MiniMaxM3QKVIndexerLinear):
            continue
        parent = name.rsplit(".", 1)[0]
        shards = {
            shard_name: filter_weights(f"{parent}.{checkpoint_name}", weights)
            for shard_name, checkpoint_name in zip(shard_names, checkpoint_names, strict=True)
        }
        module.load_five_way_weights(shards)
        loaded_modules.append(name)
        for checkpoint_name in checkpoint_names:
            prefix = f"{parent}.{checkpoint_name}"
            if hasattr(weights, "mark_consumed"):
                weights.mark_consumed(prefix)
            else:
                for key in list(weights.keys()):
                    if key.startswith(f"{prefix}."):
                        del weights[key]
    return loaded_modules


# Layer-boundary RMSNorms whose Gemma (1 + weight) scaling is folded into the
# stored weight at load time so the runtime norm is a plain RMSNorm (see
# MiniMaxM3DecoderLayer.__init__ / MiniMaxM3Model.__init__). These are exactly
# the norms that drive the DeepSeek-V3-style fused AllReduce+residual+RMSNorm
# epilogue, whose kernel has no Gemma offset. The per-head q/k/index norms are
# intentionally excluded: they feed the separate fused_qk_norm_rope kernel,
# which handles Gemma directly and stays use_gemma=True.
_M3_BOUNDARY_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
)
_M3_FINAL_NORM_KEY = "model.norm.weight"


def _fold_gemma_boundary_norm_weights(weights):
    """Fold Gemma (1 + weight) into the layer-boundary RMSNorm weights.

    MiniMax-M3 stores every RMSNorm as a Gemma norm (use_gemma_norm=True), which
    computes (1 + weight) * x. The layer-boundary norms are constructed as plain
    norms (use_gemma=False, weight * x) so they can drive the fused
    AllReduce+RMSNorm kernels, so their stored weights must be pre-incremented by
    1.0. This is a numerically exact, load-time-only rewrite; the resulting norm
    is identical to the original Gemma norm on every path.

    Only the decoder input_layernorm / post_attention_layernorm and the final
    model.norm are touched. A no-op for keys that are absent (partial load) so it
    is safe to call unconditionally, but it must only run when the checkpoint
    actually uses Gemma norms (guarded by the caller).
    """
    for key in list(weights.keys()):
        if key.endswith(_M3_BOUNDARY_NORM_SUFFIXES) or key == _M3_FINAL_NORM_KEY:
            w = weights[key]
            w = w[:] if hasattr(w, "__getitem__") else w
            weights[key] = w + 1.0
    return weights


class _LogitsProcessor(LogitsProcessor):
    """The stock logits path, with the last-token LM head of an eager step of at most 128 rows run as one GEMM that
    writes fp32 logits bit for bit `lm_head(x).float()` (ops.lmhead; each row count is checked against the stock
    path on its first call)."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Linear,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        if return_context_logits or keep_lm_head_dtype or is_torch_compiling():
            return super().forward(
                hidden_states,
                lm_head,
                attn_metadata,
                return_context_logits,
                keep_lm_head_dtype=keep_lm_head_dtype,
            )
        if attn_metadata is not None:
            last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
            last = hidden_states[last_tokens]
        else:
            last = hidden_states[-1]
        fused = _lmhead.logits(last, lm_head)
        if fused is not None:
            return fused
        return widen_logits_to_fp32(lm_head(last))


class MiniMaxM3ForCausalLM(SpecDecOneEngineForCausalLM[MiniMaxM3Model, PretrainedConfig]):
    """Text-only M3.1 model."""

    # The graphed prefill steps run compiled; every other step runs this model eagerly (its row-count-selected paths
    # are eager only), not an FX fallback.
    use_fx_for_pcg_fallback = False

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> Literal["V2"]:
        """The MSA KV cache manager is a V2-core manager."""
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """The C++ transceiver cannot drive a V2-core cache manager; disaggregated serving uses the Python one."""
        return "PYTHON"

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        if is_minimax_m3_vl_config(model_config.pretrained_config):
            model_config = get_text_model_config(model_config)
        super().__init__(MiniMaxM3Model(model_config), model_config)
        self.logits_processor = _LogitsProcessor()

    def load_weights(
        self,
        weights: Dict,
        weight_mapper: Optional[BaseWeightMapper] = None,
        params_map: Optional[Dict[str, str]] = None,
        allow_partial_loading: bool = False,
    ) -> None:
        # compressed-tensors NVFP4 experts load under the modelopt names.
        weights = convert_compressed_tensors_nvfp4_weights(weights)
        # Pack the five-way projection with MiniMax-specific TP sharding before the generic mapper runs.
        packed_projection_modules = _load_qkv_index_proj_weights(self, weights)
        # Fold Gemma (1 + weight) into the layer-boundary RMSNorm weights so the runtime boundary norms are plain.
        if bool(getattr(self.config, "use_gemma_norm", False)):
            weights = _fold_gemma_boundary_norm_weights(weights)
        if weight_mapper is None:
            weight_mapper = MiniMaxM3HfWeightMapper()
        # The generic mapper understands three-way QKV fusion, not the already-loaded five-way projection.
        weight_mapper.add_skip_modules(packed_projection_modules)
        weight_mapper.init_model_and_config(self, self.model_config)
        merged_params_map = {**MINIMAX_M3_PARAMS_MAP, **(params_map or {})}
        super().load_weights(
            weights=weights,
            weight_mapper=weight_mapper,
            params_map=merged_params_map,
            allow_partial_loading=allow_partial_loading,
        )
        # The aligned NVFP4 dequant scales the sparse prefill reads are created at warmup; refresh their contents after
        # a refit (a new allocation would leave a captured graph reading the old buffer).
        for layer in self.model.layers:
            attention = layer.self_attn
            if getattr(attention.attn, "_msa_nvfp4_dequant_scales", None) is not None:
                _aligned_nvfp4_dequant_scales(
                    attention.attn, attention.qkv_proj.kv_scales, refresh=True
                )

    def setup_aliases(self) -> None:
        """Chain each decoder layer's boundary norm (the next layer's input_layernorm, or the final model norm for the
        last layer) and the next layer's QKV projection it feeds; put this target's MXFP8 linear method on every MXFP8
        linear; give every sparse layer's MSA backend the combine's MXFP8 sink. Wired after weight load."""
        super().setup_aliases()
        install(self)
        layers = self.model.layers
        num_layers = len(layers)
        for idx, layer in enumerate(layers):
            if idx == num_layers - 1:
                layer.next_layer_layernorm = self.model.norm
                layer.next_layer_qkv_proj = None
            else:
                layer.next_layer_layernorm = layers[idx + 1].input_layernorm
                next_qkv_proj = layers[idx + 1].self_attn.qkv_proj
                layer.next_layer_qkv_proj = (
                    next_qkv_proj
                    if isinstance(
                        getattr(next_qkv_proj, "quant_method", None), Dep4ctxMXFP8LinearMethod
                    )
                    else None
                )
            if isinstance(
                getattr(layer.self_attn.o_proj, "quant_method", None), Dep4ctxMXFP8LinearMethod
            ):
                layer.self_attn.attn.msa_sparse_out_mxfp8_sink = _c1_sink


def _strip_language_model_prefix(
    weights: TMapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Strip the `language_model.` prefix and drop deferred multimodal/MTP keys.

    Returns `(text_weights, ignored)` where `ignored` maps each deferred-or-multimodal source key to the reason it
    was skipped.
    """
    text_weights: Dict[str, Any] = {}
    ignored: Dict[str, str] = {}
    for key, value in weights.items():
        if key.startswith(_VL_PREFIXES):
            for prefix in _VL_PREFIXES:
                if key.startswith(prefix):
                    ignored[key] = f"deferred multimodal branch: {prefix.rstrip('.')}"
                    break
            continue
        if not key.startswith("language_model."):
            # Unknown top-level keys are kept for the inner loader so it can surface a clear error.
            text_weights[key] = value
            continue
        rest = key[len("language_model.") :]
        if rest.startswith("model.mtp."):
            ignored[key] = "MTP (multi-token prediction) not implemented"
            continue
        text_weights[rest] = value
    return text_weights, ignored


@PrefillCudaGraph.supported()
class ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx(MiniMaxM3ForCausalLM):
    """MiniMax-M3.1-Flash context (prefill) worker, sm_103, attention DP 4 + EP4 experts, text only.

    The disaggregated context role (tp 4, moe_ep 4, attention DP on) with the MegaMoE CuTe DSL routed experts, an NVFP4
    main KV cache and an NVFP4 index-K cache. The checkpoint declares the vision-language wrapper: weights load as the
    built-in VL class loads its text stream (vision branches dropped, `language_model.` stripped), and a request
    carrying image or video data is refused.
    """

    # The engine builds this target's MSA backend, its step metadata and the family KV cache manager; the context
    # indexer's proxy plan takes 128-row query tiles and the GB300 KV-split ladder (msa_ctx.MSA_POLICY).
    runtime_hooks = runtime_hooks_compat.build(
        _msa_ctx.run_hooks(),
        msa=_msa_ctx.MSA_POLICY,
        target=__name__,
    )

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        assert torch.cuda.get_device_capability() == _SM, (
            f"this target is built for sm_{_SM[0]}{_SM[1]}, the device is sm_"
            f"{''.join(map(str, torch.cuda.get_device_capability()))}"
        )
        mapping = model_config.mapping
        if not mapping.enable_attention_dp:
            raise ValueError(
                "the MiniMax-M3.1 dep4ctx target runs attention DP (no TP all-reduce); got attention DP off"
            )
        super().__init__(model_config)
        # The native MXFP8 autotuner also tunes the exact M = 256..2048 profiles the prefill graphs replay.
        tune_small_m(int(getattr(model_config, "max_num_tokens", 0) or 0))

    def load_weights(
        self,
        weights: Dict,
        weight_mapper: Optional[BaseWeightMapper] = None,
        params_map: Optional[Dict[str, str]] = None,
        allow_partial_loading: bool = False,
    ) -> None:
        text_or_other_weights, _ = split_multimodal_weights(weights)
        text_weights, ignored = _strip_language_model_prefix(text_or_other_weights)
        self.last_ignored_weight_keys: Dict[str, str] = ignored
        super().load_weights(
            weights=text_weights,
            weight_mapper=weight_mapper,
            params_map=params_map,
            allow_partial_loading=allow_partial_loading,
        )

    def forward(
        self,
        attn_metadata: "AttentionMetadata",
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        for param in kwargs.pop("multimodal_params", None) or []:
            data = getattr(param, "multimodal_data", None) or {}
            if isinstance(data, dict) and (data.get("image") or data.get("video")):
                raise ValueError(
                    "the MiniMax-M3.1 dep4ctx target is text only: image / video input is not served"
                )
        return super().forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_context_logits=return_context_logits,
            **kwargs,
        )
