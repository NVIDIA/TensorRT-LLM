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
"""Qualified model profiles for sharing post-transform weights.

Staged post-load hooks make it possible to receive weights that already use
their final runtime layout. They do not prove that every root model and feature
combination is safe to skip one-shot transforms. This module records the exact
profiles that have completed that qualification.

The registry deliberately matches root classes by identity rather than
``isinstance``. A subclass must have its own profile unless it was explicitly
qualified under the same architecture and lifecycle contract.
"""

from __future__ import annotations

import abc
import importlib
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from torch import nn

# Stable identifier for the tensor names, layouts, aliases, and receiver-side
# finalization contract produced by the currently qualified Llama target path.
# Never change the meaning of an existing ABI ID. Introduce a new ID whenever
# a transform changes transferred tensor semantics or the receiver must
# interpret/finalize the transferred state differently.
LLAMA_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-llama-target-layout-v1"
# Stable contract for unquantized Qwen2 dense fused-QKV and fused-gate-up
# tensors plus the target-only receiver finalization used by its first profile.
QWEN2_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-qwen2-dense-target-layout-v1"
# Stable contract for unquantized Qwen3 dense fused-QKV and fused-gate-up
# tensors, Q/K norm state, and target-only receiver finalization.
QWEN3_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-qwen3-dense-target-layout-v1"
# Stable contract for the Qwen3 dense layout above when `lm_head.weight` is an
# alias of `model.embed_tokens.weight`. The shared table is one transferred
# tensor, named `model.embed_tokens.weight`; no `lm_head.weight` tensor is
# transferred, and the receiver's constructor rebuilds the alias.
QWEN3_DENSE_TIED_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-qwen3-dense-tied-target-layout-v1"
# Stable contract for Qwen3 dense rows with FP8 block-scale (128x128) weights:
# every Linear the realized quant config quantizes holds E4M3 weights [N, K],
# FP32 [ceil(N/128), ceil(K/128)] block scales, and 0-dim FP32 `input_scale`
# and `inv_input_scale` as loaded (1.0 unless a non-fused projection's
# checkpoint stores an input scale). All other tensors, the Q/K norm state, and
# the target-only receiver finalization follow the Qwen3 dense contract, and no
# one-shot transform changes them.
QWEN3_DENSE_FP8_BLOCK128_FP32SCALE_POST_TRANSFORM_LAYOUT_ABI_V1 = (
    "trtllm-qwen3-dense-fp8-block128-fp32scale-target-layout-v1"
)
# Stable contract for unquantized Mistral dense fused-QKV and fused-gate-up
# tensors plus target-only receiver finalization. Mistral shares the dense
# decoder base class with Llama but is a distinct root with its own contract.
MISTRAL_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-mistral-dense-target-layout-v1"
# Stable contract for unquantized Phi3 dense fused-QKV and fused-gate-up
# tensors plus target-only receiver finalization. Phi3 checkpoints store both
# projections pre-fused and the root splits them per TP rank while loading.
PHI3_DENSE_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-phi3-dense-target-layout-v1"
# Stable contract for the unquantized Qwen3.5 dense vision-language root: the
# vision tower's fused-QKV tensors, the gated-delta-net input projections in
# their dense per-rank `[Q|K|V|Z]` and `[b|a]` row order, rank-interleaved
# `conv1d` weights and fp32 `A_log`/`dt_bias`, gated fused-QKV attention with
# Q/K norm state, fused gate-up MLP tensors, and complete-model receiver
# finalization.
QWEN3_5_DENSE_VL_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-qwen3_5-dense-vl-complete-layout-v1"
# Stable contract for unquantized Qwen3 MoE fused-QKV tensors, Q/K norm state,
# the replicated router weight, CUTLASS routed-expert tensors (`w3_w1_weight`
# with the up projection before the gate projection, and `w2_weight`)
# partitioned by MoE TP or EP, and target-only receiver finalization. Routed
# expert layouts differ per MoE implementation, so another implementation
# needs its own ID.
QWEN3_MOE_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-qwen3-moe-cutlass-target-layout-v1"
# Stable contract for the unquantized DeepSeek-V3 MLA + MoE root: per layer the
# MLA `kv_a_proj_with_mqa`, `q_proj` (or `q_a_proj`/`q_b_proj`), and
# `kv_a_layernorm` as loaded; `kv_b_proj` re-laid out per tensor-parallel head
# split as `[all K-nope rows; all V rows]`; the `k_b_proj_trans`
# `[heads, kv_lora_rank, qk_nope_head_dim]` absorption weight; `v_b_proj` as a
# view of the V rows of `kv_b_proj.weight`; a dense gated MLP in the first
# layer; and, in every later layer, an fp32 `e_score_correction_bias` on the
# replicated router, a fused gate-up shared-expert MLP, and CUTLASS routed
# experts (`w3_w1_weight` with the up projection before the gate projection,
# and `w2_weight`) partitioned by MoE TP or EP, plus target-only receiver
# finalization. The shared experts stay separate from the routed experts.
DEEPSEEK_V3_MLA_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1 = (
    "trtllm-deepseek-v3-mla-cutlass-target-layout-v1"
)
# Stable contract for the GLM-5 DSA + MoE root with FP8 block-scale (128x128)
# weights on SM90. Every Linear that the realized quant config quantizes holds
# E4M3 weights [N, K], FP32 [ceil(N/128), ceil(K/128)] block scales, and 0-dim
# FP32 `input_scale` and `inv_input_scale` as loaded: per layer the fused
# `kv_a_proj_with_mqa` (the `q_a_proj` rows before the `kv_a_proj_with_mqa`
# rows), `q_b_proj`, `o_proj`, the indexer's `wq_b`, and the gated MLP, which is
# dense in the first three layers and the fused gate-up shared-expert MLP in
# every later layer. `kv_b_proj` holds BF16 weights dequantized from the
# checkpoint, re-laid out per tensor-parallel head split as
# `[all K-nope rows; all V rows]`, with the `k_b_proj_trans` absorption weight
# and `v_b_proj` as a view of its V rows, as in the DeepSeek-V3 contract. Every
# layer owns a DSA indexer whose `wk` and `weights_proj` projections and
# `k_norm` are fp32. `wk` holds the checkpoint's `wk` as loaded: for an FP8
# checkpoint, its E4M3 values cast to fp32 without the `weight_scale_inv` block
# scale. Dropping that scale is a known loader defect, not an intended layout;
# fixing it changes these bytes and needs a new ABI id. Every
# MoE layer has an fp32 `e_score_correction_bias` on the replicated BF16 router
# and DeepGEMM Hopper routed experts (`w3_w1_weight` with the up projection
# before the gate projection, `w2_weight`, and their FP32 block scales)
# partitioned by MoE TP or EP. The target-only receiver finalization rebuilds
# each indexer's fused `wk` and `weights_proj` projection, which is not
# transferred.
GLM5_DSA_FP8_BLOCK_SM90_POST_TRANSFORM_LAYOUT_ABI_V1 = (
    "trtllm-glm5-dsa-fp8-block-sm90-target-layout-v1"
)
# Stable contract for the DeepSeek-V4 sparse-attention + MoE root on SM90, with
# MXFP4 routed experts and FP8 block-scale (128x128) weights elsewhere. Every
# FP8 Linear holds E4M3 weights [N, K], FP32 [ceil(N/128), ceil(K/128)] block
# scales that the loader converted from UE8M0, and 0-dim FP32 `input_scale` and
# `inv_input_scale`. These Linears are the fused `kv_a_proj_with_mqa` (the
# `wq_a` rows before the `wkv` rows), `q_b_proj`, `o_b_proj`, each indexer's
# `wq_b`, and the fused gate-up shared-expert MLP. `o_a_proj` holds this rank's
# output groups as BF16 [local_groups, o_lora_rank, num_heads * head_dim /
# o_groups], dequantized while loading. Here `local_groups` is this rank's share
# of the `o_groups` groups, and `num_heads` counts the heads of all ranks.
# `o_a_proj_scale` keeps the FP32 block scales of those groups. Every layer
# holds an `attn_sink` with this rank's heads in fp32. A compressed layer's
# compressor holds the BF16 `wkv` and `wgate` rows in one `wkv_gate` weight, a
# norm, and an fp32 `ape`. A layer with compression ratio 4 also holds an
# indexer. The indexer holds a BF16 `weights_proj`, its own compressor, and a
# `wk` and `k_norm` that V4 does not read. `wk` is fp32, or BF16 when
# `TRTLLM_DSA_INDEXER_BF16=1` is set, and the transfer rejects a donor and a
# receiver with different `wk` dtypes. Each layer holds fp32 hyper-connection
# parameters for attention and MoE, and the model holds those of its `hc_head`.
# The routers of the first `num_hash_layers` layers hold an int32 `tid2eid` hash
# table; the others hold an fp32 `e_score_correction_bias`. The routed experts
# are CUTLASS W4A16 MXFP4 tensors, partitioned by MoE TP or EP. `w3_w1_weight`
# (up rows before gate rows) and `w2_weight` hold two FP4 values per uint8, with
# interleaved UE8M0 `fc31_weight_scale` and `fc2_weight_scale`. The receiver's
# `setup_aliases()` wires each decoder layer to the next layer's input norm and
# hyper-connection, and no hook rebuilds a tensor.
DEEPSEEK_V4_MXFP4_SM90_POST_TRANSFORM_LAYOUT_ABI_V1 = (
    "trtllm-deepseek-v4-mxfp4-sm90-target-layout-v1"
)
_MISSING = object()


def _canonical_string(value: object) -> str | None:
    if value is None:
        return None
    value = getattr(value, "value", value)
    if isinstance(value, (str, int, float, bool)):
        return str(value).removeprefix("torch.")
    rendered_value = str(value)
    return rendered_value.removeprefix("torch.") if rendered_value.startswith("torch.") else None


def _canonical_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _canonical_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _realized_rope_fusion(model: nn.Module) -> bool | None:
    realized_values: set[bool] = set()
    for module in model.modules():
        value = getattr(module, "rope_fusion", _MISSING)
        if value is _MISSING:
            continue
        canonical_value = _canonical_bool(value)
        if canonical_value is None:
            return None
        realized_values.add(canonical_value)
    return realized_values.pop() if len(realized_values) == 1 else None


def _realized_sliding_window(model: nn.Module) -> str | None:
    """Summarize the sliding-window attention realized by a constructed model.

    Attention modules that can apply a window expose `attention_window_size`.
    The result is `none` when every exposing module applies full attention,
    `uniform` when all exposing modules share one positive window, `mixed` when
    windowed and full-attention layers coexist or windows differ, and `None`
    when no module exposes the attribute or a value is not a positive `int`.
    """
    realized_values: set[int | None] = set()
    for module in model.modules():
        value = getattr(module, "attention_window_size", _MISSING)
        if value is _MISSING:
            continue
        if value is None:
            realized_values.add(None)
            continue
        window_size = _canonical_int(value)
        if window_size is None or window_size <= 0:
            return None
        realized_values.add(window_size)
    if not realized_values:
        return None
    if realized_values == {None}:
        return "none"
    return "uniform" if len(realized_values) == 1 else "mixed"


def _realized_dsa_indexers(model: nn.Module) -> list[nn.Module | None]:
    """Return the indexer of every DSA sparse-attention module, in module order.

    A DSA attention module carries `sparse_params` whose `algorithm` is `dsa`.
    It owns an `indexer` module when it computes its own top-k, and holds
    `None` when it reuses the top-k of an earlier layer (cross-layer indexer
    sharing). The list is empty when the model has no DSA module.
    """
    return [
        getattr(module, "indexer", None)
        for module in model.modules()
        if getattr(getattr(module, "sparse_params", None), "algorithm", None) == "dsa"
    ]


def _realized_dsa_indexer_sharing(model: nn.Module) -> bool | None:
    """Whether any DSA layer reuses another layer's top-k instead of owning an indexer.

    `None` when the model has no DSA module.
    """
    indexers = _realized_dsa_indexers(model)
    if not indexers:
        return None
    return any(indexer is None for indexer in indexers)


def _realized_dsa_indexer_projection_dtype(model: nn.Module) -> str | None:
    """Return the dtype of the DSA indexers' `wk` and `weights_proj` projections.

    The `TRTLLM_DSA_INDEXER_BF16` environment variable selects it when the
    model is built. The result is `None` when no DSA layer owns an indexer,
    when any indexer lacks `wk` or `weights_proj`, or when the projections do
    not share one dtype.
    """
    dtypes: set[str | None] = set()
    for indexer in _realized_dsa_indexers(model):
        if indexer is None:
            continue
        for projection_name in ("wk", "weights_proj"):
            projection = getattr(indexer, projection_name, None)
            if projection is None:
                return None
            dtypes.add(_canonical_string(getattr(projection, "dtype", None)))
    return dtypes.pop() if len(dtypes) == 1 else None


def _realized_sparse_attention_algorithm(model: nn.Module) -> str | None:
    """Return the sparse-attention algorithm of a constructed model's attention modules.

    A sparse attention module carries `sparse_params` with an `algorithm`, such
    as `dsa` or `deepseek_v4`. The result is `None` when no module carries
    sparse parameters, or when the modules do not share one algorithm.
    """
    algorithms = {
        _canonical_string(getattr(module.sparse_params, "algorithm", None))
        for module in model.modules()
        if getattr(module, "sparse_params", None) is not None
    }
    return algorithms.pop() if len(algorithms) == 1 else None


def _declared_layerwise_quant_algorithm(quant_config_dict: object) -> str | None:
    """Summarize the quantization algorithms of a model's per-layer quant configs.

    DeepSeek-V4, for example, gives each routed-expert layer an MXFP4 config
    beside the global FP8 config. The result is `none` without per-layer
    configs, the algorithm when every per-layer config shares one, and `mixed`
    when they differ. It is `None` when the configs are unknown or a config
    has no `quant_algo`.
    """
    if quant_config_dict is None:
        return "none"
    if not isinstance(quant_config_dict, dict):
        return None
    if not quant_config_dict:
        return "none"
    algorithms = {
        _canonical_optional_string(layer_quant_config, "quant_algo")
        for layer_quant_config in quant_config_dict.values()
    }
    if None in algorithms:
        return None
    return algorithms.pop() if len(algorithms) == 1 else "mixed"


def _same_weight_memory(first: object, second: object) -> bool | None:
    """Whether two weights are one tensor or identical views of the same memory.

    Meta tensors have no memory to compare, so distinct meta tensors count as
    unshared. Returns `None` when either weight is not a tensor.
    """
    if first is second:
        return True
    try:
        if first.is_meta or second.is_meta:
            return False
        first_view = (
            first.device,
            first.dtype,
            first.data_ptr(),
            tuple(first.shape),
            first.stride(),
        )
        second_view = (
            second.device,
            second.dtype,
            second.data_ptr(),
            tuple(second.shape),
            second.stride(),
        )
    except (AttributeError, RuntimeError, TypeError):
        return None
    # Distinct empty tensors can both report a null data pointer.
    return first_view == second_view and first_view[2] != 0


def _realized_tied_word_embeddings(model: nn.Module) -> bool | None:
    """Report whether a constructed model's LM head reads its token-embedding table.

    The head is the one submodule named `lm_head` and the table is the one
    submodule named `embed_tokens`, at any depth. The result is `True` when
    their weights are the same tensor or identical views of the same memory,
    and `False` when they are distinct tensors. It is `None` when the model
    does not have exactly one of each, or when either has no tensor weight.

    Matching by trailing name is deliberate: a root that holds a second head
    or table, such as an in-tree MTP or draft model, always gets `None`, so no
    profile that constrains the tie qualifies it. Such a root needs its own
    rule for which head and table to compare before a profile can qualify it.
    """
    weights: dict[str, list[object]] = {"lm_head": [], "embed_tokens": []}
    for name, module in model.named_modules():
        module_weights = weights.get(name.rpartition(".")[2])
        if module_weights is not None:
            module_weights.append(getattr(module, "weight", None))
    head_weights, table_weights = weights["lm_head"], weights["embed_tokens"]
    if len(head_weights) != 1 or len(table_weights) != 1:
        return None
    if head_weights[0] is None or table_weights[0] is None:
        return None
    return _same_weight_memory(head_weights[0], table_weights[0])


def _tie_mismatch_reason(declared: bool | None, realized: bool | None) -> str:
    """Explain, for logs, how a declared embedding tie and the realized one disagree."""
    if realized is None:
        found = "the model has no single lm_head and embed_tokens weight pair to compare"
    else:
        sharing = "shared" if realized else "distinct"
        found = f"the model's lm_head and embed_tokens weights are {sharing}"
    if declared is None:
        return f"the config declares no boolean tie_word_embeddings, and {found}"
    return f"the config declares tie_word_embeddings={declared}, but {found}"


def _canonical_optional_string(container: object, attribute: str) -> str | None:
    value = getattr(container, attribute, _MISSING)
    if value is _MISSING:
        return None
    return "none" if value is None else _canonical_string(value)


def _declared_weight_block_size(pretrained_config: object) -> tuple[int, ...] | None:
    """Return the weight block size a checkpoint's quantization config declares.

    Hugging Face FP8 checkpoints declare `weight_block_size` in
    `quantization_config`, either as a dict entry or as an attribute of a parsed
    config. The result is `None` when no block size is declared or the value is
    not a non-empty sequence of `int`, so a row that constrains
    `weight_block_sizes` rejects it.
    """
    quantization_config = getattr(pretrained_config, "quantization_config", None)
    if isinstance(quantization_config, dict):
        block_size = quantization_config.get("weight_block_size")
    else:
        block_size = getattr(quantization_config, "weight_block_size", None)
    if not isinstance(block_size, (list, tuple)) or not block_size:
        return None
    canonical_block_size = tuple(_canonical_int(value) for value in block_size)
    return None if None in canonical_block_size else canonical_block_size


@dataclass(frozen=True)
class PostTransformConfigIdentity:
    """Canonical model identity captured before constructor normalization."""

    architecture: str | None
    model_type: str | None

    @classmethod
    def from_model_config(cls, model_config: object) -> "PostTransformConfigIdentity":
        """Capture registry dimensions from a resolved pre-construction config."""

        pretrained_config = getattr(model_config, "pretrained_config", None)
        architectures = getattr(pretrained_config, "architectures", None)
        architecture = (
            architectures[0]
            if isinstance(architectures, (list, tuple))
            and architectures
            and isinstance(architectures[0], str)
            else None
        )
        configured_model_type = getattr(pretrained_config, "model_type", None)
        model_type = configured_model_type if isinstance(configured_model_type, str) else None
        return cls(architecture=architecture, model_type=model_type)


@dataclass(frozen=True)
class PostTransformRuntimeConfig:
    """Resolved runtime dimensions used to bound qualification evidence."""

    dtype: str | None
    quant_algorithm: str | None
    kv_cache_quant_algorithm: str | None
    layerwise_quantization: bool | None
    force_dynamic_quantization: bool | None
    lora_enabled: bool | None
    sparse_attention_enabled: bool | None
    attention_backend: str | None
    moe_backend: str | None
    tp_size: int | None
    pp_size: int | None
    cp_size: int | None
    moe_tp_size: int | None
    moe_ep_size: int | None
    # MoE cluster (smart-router) parallel size from the final mapping.
    moe_cluster_size: int | None
    attention_tp_size: int | None
    attention_cp_size: int | None
    attention_dp: bool | None
    multi_node: bool | None
    # The declared `tie_word_embeddings` flag, or `None` when a constructed
    # model does not realize the declared value.
    tied_word_embeddings: bool | None
    rope_type: str | None
    rope_fusion: bool | None
    # Realized sliding-window attention: `none`, `uniform`, `mixed`, or `None`
    # when the constructed model does not determine it.
    sliding_window: str | None
    # SM version (`major * 10 + minor`) of the GPU that runs the load, or `None`
    # when the caller did not supply it. Quantized transforms can realize a
    # different tensor layout per architecture. A row that constrains
    # `sm_versions` rejects an unknown SM, so the default fails closed.
    sm_version: int | None = None
    # Weight block size declared by the checkpoint's Hugging Face quantization
    # config, or `None` when it declares none. A row that constrains
    # `weight_block_sizes` rejects an undeclared block size.
    weight_block_size: tuple[int, ...] | None = None
    # MoE layer layout declared by a DeepSeek-style checkpoint config: the
    # layers before `first_k_dense_replace` run a dense MLP, and a later layer
    # runs MoE when its index is a multiple of `moe_layer_freq`. Each is `None`
    # when the config declares no integer value, so a row that constrains
    # `first_k_dense_replaces` or `moe_layer_freqs` rejects it.
    first_k_dense_replace: int | None = None
    moe_layer_freq: int | None = None
    # Whether a DSA sparse-attention layer of the constructed model reuses the
    # top-k of an earlier layer instead of owning an indexer, and the dtype of
    # the DSA indexers' `wk` and `weights_proj` projections. Both are `None` for
    # a model without DSA layers; the dtype is also `None` when the indexers do
    # not share one.
    dsa_indexer_sharing: bool | None = None
    dsa_indexer_projection_dtype: str | None = None
    # Sparse-attention algorithm that the constructed model's attention modules
    # share, such as `dsa` or `deepseek_v4`. It is `None` for dense attention,
    # or when the modules use different algorithms.
    sparse_attention_algorithm: str | None = None
    # Quantization algorithm of the per-layer quant configs: `none` without
    # them, their shared algorithm, `mixed` when they differ, or `None` when
    # they are unknown.
    layerwise_quant_algorithm: str | None = None

    @classmethod
    def from_model_config(
        cls,
        model_config: object,
        *,
        model: nn.Module | None = None,
        sm_version: int | None = None,
    ) -> "PostTransformRuntimeConfig":
        """Capture the support-matrix dimensions from a final model config.

        Args:
            model_config: Final model config of the concrete load.
            model: Constructed root model, used for dimensions that only the
                built modules realize.
            sm_version: SM version of the device that runs the load. The caller
                supplies it so this module does not depend on CUDA.

        Returns:
            The canonical runtime dimensions of the load.
        """

        pretrained_config = getattr(model_config, "pretrained_config", None)
        quant_config = getattr(model_config, "quant_config", None)
        quant_config_dict = getattr(model_config, "quant_config_dict", _MISSING)
        lora_config = getattr(model_config, "lora_config", _MISSING)
        sparse_attention_config = getattr(model_config, "sparse_attention_config", _MISSING)
        mapping = getattr(model_config, "mapping", None)
        multi_node = _canonical_bool(mapping.is_multi_node()) if mapping is not None else None

        if quant_config_dict is _MISSING:
            layerwise_quantization = None
        elif quant_config_dict is None:
            layerwise_quantization = False
        elif isinstance(quant_config_dict, dict):
            layerwise_quantization = bool(quant_config_dict)
        else:
            layerwise_quantization = None

        rope_scaling = getattr(pretrained_config, "rope_scaling", None)
        if rope_scaling is None:
            rope_type = "default"
        elif isinstance(rope_scaling, dict):
            rope_type = _canonical_string(rope_scaling.get("rope_type", rope_scaling.get("type")))
        else:
            rope_type = None

        rope_fusion = _realized_rope_fusion(model) if model is not None else None
        sliding_window = _realized_sliding_window(model) if model is not None else None
        # A constructed model must realize the declared tie, so the config flag
        # can neither claim nor hide an `lm_head`/`embed_tokens` alias.
        tied_word_embeddings = _canonical_bool(
            getattr(pretrained_config, "tie_word_embeddings", None)
        )
        if model is not None:
            realized_tie = _realized_tied_word_embeddings(model)
            if realized_tie != tied_word_embeddings:
                # Qualification reports only the dimension; log the cause at
                # debug level, since loads that never use MX also get here.
                logger.debug(
                    "Post-transform qualification treats tied_word_embeddings as unknown: "
                    + _tie_mismatch_reason(tied_word_embeddings, realized_tie)
                )
                tied_word_embeddings = None

        return cls(
            dtype=_canonical_string(getattr(model_config, "torch_dtype", None)),
            quant_algorithm=_canonical_optional_string(quant_config, "quant_algo"),
            kv_cache_quant_algorithm=_canonical_optional_string(
                quant_config, "kv_cache_quant_algo"
            ),
            layerwise_quantization=layerwise_quantization,
            force_dynamic_quantization=_canonical_bool(
                getattr(model_config, "force_dynamic_quantization", None)
            ),
            lora_enabled=None if lora_config is _MISSING else lora_config is not None,
            sparse_attention_enabled=(
                None if sparse_attention_config is _MISSING else sparse_attention_config is not None
            ),
            attention_backend=_canonical_string(getattr(model_config, "attn_backend", None)),
            moe_backend=_canonical_string(getattr(model_config, "moe_backend", None)),
            tp_size=_canonical_int(getattr(mapping, "tp_size", None)),
            pp_size=_canonical_int(getattr(mapping, "pp_size", None)),
            cp_size=_canonical_int(getattr(mapping, "cp_size", None)),
            moe_tp_size=_canonical_int(getattr(mapping, "moe_tp_size", None)),
            moe_ep_size=_canonical_int(getattr(mapping, "moe_ep_size", None)),
            moe_cluster_size=_canonical_int(getattr(mapping, "moe_cluster_size", None)),
            attention_tp_size=_canonical_int(getattr(mapping, "attn_tp_size", None)),
            attention_cp_size=_canonical_int(getattr(mapping, "attn_cp_size", None)),
            attention_dp=_canonical_bool(getattr(mapping, "enable_attention_dp", None)),
            multi_node=multi_node,
            tied_word_embeddings=tied_word_embeddings,
            rope_type=rope_type,
            rope_fusion=rope_fusion,
            sliding_window=sliding_window,
            sm_version=_canonical_int(sm_version),
            weight_block_size=_declared_weight_block_size(pretrained_config),
            first_k_dense_replace=_canonical_int(
                getattr(pretrained_config, "first_k_dense_replace", None)
            ),
            moe_layer_freq=_canonical_int(getattr(pretrained_config, "moe_layer_freq", None)),
            dsa_indexer_sharing=(
                _realized_dsa_indexer_sharing(model) if model is not None else None
            ),
            dsa_indexer_projection_dtype=(
                _realized_dsa_indexer_projection_dtype(model) if model is not None else None
            ),
            sparse_attention_algorithm=(
                _realized_sparse_attention_algorithm(model) if model is not None else None
            ),
            layerwise_quant_algorithm=(
                None
                if quant_config_dict is _MISSING
                else _declared_layerwise_quant_algorithm(quant_config_dict)
            ),
        )


@dataclass(frozen=True)
class PostTransformRuntimeConstraints:
    """Allowed values for one qualified runtime support-matrix row."""

    _DIMENSIONS: ClassVar[tuple[tuple[str, str], ...]] = (
        ("dtypes", "dtype"),
        ("quant_algorithms", "quant_algorithm"),
        ("kv_cache_quant_algorithms", "kv_cache_quant_algorithm"),
        ("layerwise_quantization", "layerwise_quantization"),
        ("force_dynamic_quantization", "force_dynamic_quantization"),
        ("lora_enabled", "lora_enabled"),
        ("sparse_attention_enabled", "sparse_attention_enabled"),
        ("attention_backends", "attention_backend"),
        ("moe_backends", "moe_backend"),
        ("tp_sizes", "tp_size"),
        ("pp_sizes", "pp_size"),
        ("cp_sizes", "cp_size"),
        ("moe_tp_sizes", "moe_tp_size"),
        ("moe_ep_sizes", "moe_ep_size"),
        ("moe_cluster_sizes", "moe_cluster_size"),
        ("attention_tp_sizes", "attention_tp_size"),
        ("attention_cp_sizes", "attention_cp_size"),
        ("attention_dp", "attention_dp"),
        ("multi_node", "multi_node"),
        ("tied_word_embeddings", "tied_word_embeddings"),
        ("rope_types", "rope_type"),
        ("rope_fusion", "rope_fusion"),
        ("sliding_windows", "sliding_window"),
        ("sm_versions", "sm_version"),
        ("weight_block_sizes", "weight_block_size"),
        ("first_k_dense_replaces", "first_k_dense_replace"),
        ("moe_layer_freqs", "moe_layer_freq"),
        ("dsa_indexer_sharing", "dsa_indexer_sharing"),
        ("dsa_indexer_projection_dtypes", "dsa_indexer_projection_dtype"),
        ("sparse_attention_algorithms", "sparse_attention_algorithm"),
        ("layerwise_quant_algorithms", "layerwise_quant_algorithm"),
    )

    dtypes: frozenset[str | None] | None = None
    quant_algorithms: frozenset[str | None] | None = None
    kv_cache_quant_algorithms: frozenset[str | None] | None = None
    layerwise_quantization: frozenset[bool | None] | None = None
    force_dynamic_quantization: frozenset[bool | None] | None = None
    lora_enabled: frozenset[bool | None] | None = None
    sparse_attention_enabled: frozenset[bool | None] | None = None
    attention_backends: frozenset[str | None] | None = None
    moe_backends: frozenset[str | None] | None = None
    tp_sizes: frozenset[int | None] | None = None
    pp_sizes: frozenset[int | None] | None = None
    cp_sizes: frozenset[int | None] | None = None
    moe_tp_sizes: frozenset[int | None] | None = None
    moe_ep_sizes: frozenset[int | None] | None = None
    moe_cluster_sizes: frozenset[int | None] | None = None
    attention_tp_sizes: frozenset[int | None] | None = None
    attention_cp_sizes: frozenset[int | None] | None = None
    attention_dp: frozenset[bool | None] | None = None
    multi_node: frozenset[bool | None] | None = None
    tied_word_embeddings: frozenset[bool | None] | None = None
    rope_types: frozenset[str | None] | None = None
    rope_fusion: frozenset[bool | None] | None = None
    sliding_windows: frozenset[str | None] | None = None
    sm_versions: frozenset[int | None] | None = None
    weight_block_sizes: frozenset[tuple[int, ...] | None] | None = None
    first_k_dense_replaces: frozenset[int | None] | None = None
    moe_layer_freqs: frozenset[int | None] | None = None
    dsa_indexer_sharing: frozenset[bool | None] | None = None
    dsa_indexer_projection_dtypes: frozenset[str | None] | None = None
    sparse_attention_algorithms: frozenset[str | None] | None = None
    layerwise_quant_algorithms: frozenset[str | None] | None = None

    def __post_init__(self) -> None:
        for constraint_name, _runtime_name in self._DIMENSIONS:
            allowed_values = getattr(self, constraint_name)
            if allowed_values is None:
                continue
            normalized_values = frozenset(allowed_values)
            if not normalized_values:
                raise ValueError(
                    f"Post-transform runtime constraint {constraint_name} must not be empty"
                )
            object.__setattr__(self, constraint_name, normalized_values)

    def unsupported_dimensions(
        self, runtime_config: PostTransformRuntimeConfig | None
    ) -> frozenset[str]:
        """Return constrained dimensions not satisfied by a concrete run."""

        unsupported = set()
        for constraint_name, runtime_name in self._DIMENSIONS:
            allowed_values = getattr(self, constraint_name)
            if allowed_values is None:
                continue
            runtime_value = (
                None if runtime_config is None else getattr(runtime_config, runtime_name)
            )
            if runtime_value not in allowed_values:
                unsupported.add(runtime_name)
        return frozenset(unsupported)

    def overlaps(self, other: "PostTransformRuntimeConstraints") -> bool:
        """Whether two rows admit at least one common runtime configuration."""

        for constraint_name, _runtime_name in self._DIMENSIONS:
            allowed_values = getattr(self, constraint_name)
            other_allowed_values = getattr(other, constraint_name)
            if (
                allowed_values is not None
                and other_allowed_values is not None
                and allowed_values.isdisjoint(other_allowed_values)
            ):
                return False
        return True


class PostTransformTransferScope(str, Enum):
    """The model component represented by a post-transform transfer.

    `TARGET_MODEL` is a text-only root. `ModelLoader` also derives it for a
    multimodal root that no profile registers, or whose language model it
    cannot determine, so such a root never matches a multimodal profile.
    `COMPLETE_MODEL` is a registered multimodal root together with its local
    multimodal encoder. `LANGUAGE_MODEL` is a registered multimodal root
    without a local encoder, for example when the encoder is disabled or runs
    in a separate disaggregated worker.
    """

    TARGET_MODEL = "target_model"
    LANGUAGE_MODEL = "language_model"
    COMPLETE_MODEL = "complete_model"


class PostTransformFeature(str, Enum):
    """Optional lifecycle features that require explicit qualification."""

    SEPARATE_DRAFT_MODEL = "separate_draft_model"
    LOCALITY_DOMAIN_LOCALIZED_WEIGHTS = "localized_weights"
    # A realized MoE expert-parallel load balancer (EPLB) places experts in
    # slots that can differ per rank and migrate at runtime.
    MOE_LOAD_BALANCER = "moe_load_balancer"
    # DWDP installs its own expert storage range on every MoE layer while the
    # mapping reports MoE TP and EP sizes of 1.
    DWDP = "dwdp"


class PostTransformQualificationReason(str, Enum):
    """Structured outcome of matching a request to a qualified profile."""

    QUALIFIED = "qualified"
    ROOT_MODEL_CLASS_NOT_REGISTERED = "root_model_class_not_registered"
    ARCHITECTURE_NOT_REGISTERED = "architecture_not_registered"
    MODEL_TYPE_NOT_REGISTERED = "model_type_not_registered"
    SPECULATIVE_MODE_NOT_REGISTERED = "speculative_mode_not_registered"
    PROTOCOL_NOT_REGISTERED = "protocol_not_registered"
    TRANSFER_SCOPE_NOT_REGISTERED = "transfer_scope_not_registered"
    RUNTIME_CONFIG_NOT_SUPPORTED = "runtime_config_not_supported"
    FEATURE_NOT_SUPPORTED = "feature_not_supported"


class RootModelIdentity(abc.ABC):
    """Describe a root model, and test for identity"""

    @property
    @abc.abstractmethod
    def class_name(self) -> str: ...

    @abc.abstractmethod
    def matches(self, candidate: type[nn.Module]) -> bool: ...


@dataclass(frozen=True)
class EagerRootModelIdentity(RootModelIdentity):
    class_: type[nn.Module]

    @property
    def class_name(self) -> str:
        return self.class_.__name__

    def matches(self, candidate: type[nn.Module]) -> bool:
        return candidate is self.class_


@dataclass(frozen=True)
class LazyRootModelIdentity(RootModelIdentity):
    module_name: str
    class_name_: str

    @property
    def class_name(self) -> str:
        # dataclass field cannot implement abstract property
        return self.class_name_

    def matches(self, candidate: type[nn.Module]) -> bool:
        """Whether ``candidate`` is the very class this reference names.

        Never really loads a module: ``candidate`` can only be this class if the
        defining module has already executed in this interpreter, so the guard
        below turns every answer that would need a load into a ``False`` and
        ``importlib.import_module`` becomes a guarded dict read on
        ``sys.modules``.
        """
        if self.module_name not in sys.modules:
            return False
        # Guarded above, so this resolves out of sys.modules without importing.
        module = importlib.import_module(self.module_name)
        return candidate is getattr(module, self.class_name)


@dataclass(frozen=True)
class PostTransformProfile:
    """One exact root-model profile qualified for post-transform sharing.

    ``root_model_class`` can be initialized with either the root class directly,
     or a ``RootModelIdentity`` instance, and will always be converted into a
     ``RootModelIdentity``.
    """

    profile_id: str
    root_model_class: RootModelIdentity | type[nn.Module]
    architecture: str
    model_type: str
    speculative_mode: str | None
    protocol_version: int
    transfer_scope: PostTransformTransferScope
    transform_abi_id: str
    runtime_constraints: PostTransformRuntimeConstraints
    supported_features: frozenset[PostTransformFeature] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.profile_id:
            raise ValueError("Post-transform profile_id must not be empty")
        if not self.architecture:
            raise ValueError("Post-transform architecture must not be empty")
        if not self.model_type:
            raise ValueError("Post-transform model_type must not be empty")
        if self.speculative_mode == "":
            raise ValueError("Post-transform speculative_mode must not be empty")
        if self.protocol_version < 1:
            raise ValueError("Post-transform protocol_version must be positive")
        if not isinstance(self.transform_abi_id, str) or not self.transform_abi_id:
            raise ValueError("Post-transform transform_abi_id must be a non-empty string")
        object.__setattr__(self, "supported_features", frozenset(self.supported_features))
        if not isinstance(self.runtime_constraints, PostTransformRuntimeConstraints):
            raise TypeError(
                "Post-transform runtime_constraints must be PostTransformRuntimeConstraints"
            )
        if not isinstance(self.root_model_class, RootModelIdentity):
            object.__setattr__(
                self, "root_model_class", EagerRootModelIdentity(self.root_model_class)
            )


@dataclass(frozen=True)
class PostTransformQualificationDecision:
    """Result of looking up a requested post-transform receiver profile."""

    reason: PostTransformQualificationReason
    profile: PostTransformProfile | None = None
    unsupported_features: frozenset[PostTransformFeature] = field(default_factory=frozenset)
    unsupported_runtime_dimensions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "unsupported_features", frozenset(self.unsupported_features))
        object.__setattr__(
            self,
            "unsupported_runtime_dimensions",
            frozenset(self.unsupported_runtime_dimensions),
        )
        if self.reason is PostTransformQualificationReason.QUALIFIED:
            if self.profile is None:
                raise ValueError("A qualified decision must include its profile")
            if self.unsupported_features or self.unsupported_runtime_dimensions:
                raise ValueError("A qualified decision cannot include unsupported dimensions")
        else:
            if self.unsupported_features and (
                self.reason is not PostTransformQualificationReason.FEATURE_NOT_SUPPORTED
            ):
                raise ValueError("Unsupported features require a feature_not_supported decision")
            if self.unsupported_runtime_dimensions and (
                self.reason is not PostTransformQualificationReason.RUNTIME_CONFIG_NOT_SUPPORTED
            ):
                raise ValueError(
                    "Unsupported runtime dimensions require a runtime_config_not_supported decision"
                )
            if (
                self.reason is PostTransformQualificationReason.FEATURE_NOT_SUPPORTED
                and not self.unsupported_features
            ):
                raise ValueError("A feature_not_supported decision must identify features")
            if (
                self.reason is PostTransformQualificationReason.RUNTIME_CONFIG_NOT_SUPPORTED
                and not self.unsupported_runtime_dimensions
            ):
                raise ValueError("A runtime_config_not_supported decision must identify dimensions")

    @property
    def qualified(self) -> bool:
        """Whether the request exactly matched a qualified profile."""

        return (
            self.reason is PostTransformQualificationReason.QUALIFIED and self.profile is not None
        )

    @property
    def transform_abi_id(self) -> str | None:
        """The qualified layout ABI, or `None` for a rejected profile."""

        return (
            self.profile.transform_abi_id if self.qualified and self.profile is not None else None
        )

    def describe(self) -> str:
        """Render the reason and the details this decision reports, for logs and errors.

        For example `reason=feature_not_supported; unsupported_features=dwdp`.
        Empty details are omitted: `qualify()` stops at a runtime mismatch
        before it checks features, so an empty feature set there does not mean
        that no unsupported feature is active.
        """

        parts = [f"reason={self.reason.value}"]
        if self.unsupported_runtime_dimensions:
            dimensions = ",".join(sorted(self.unsupported_runtime_dimensions))
            parts.append(f"unsupported_runtime_dimensions={dimensions}")
        if self.unsupported_features:
            features = ",".join(sorted(feature.value for feature in self.unsupported_features))
            parts.append(f"unsupported_features={features}")
        return "; ".join(parts)


@dataclass(frozen=True)
class PostTransformProfileRegistry:
    """Immutable collection of audited post-transform profiles."""

    profiles: tuple[PostTransformProfile, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "profiles", tuple(self.profiles))

        profile_ids: set[str] = set()
        # Keyed by root class *name*: resolving a LazyRootModelClass here would
        # import every profiled model's module just to construct the registry.
        profile_keys: dict[
            tuple[str, str, str, str | None, int, PostTransformTransferScope],
            list[PostTransformProfile],
        ] = {}
        for profile in self.profiles:
            if profile.profile_id in profile_ids:
                raise ValueError(f"Duplicate post-transform profile_id: {profile.profile_id!r}")
            profile_ids.add(profile.profile_id)

            key = (
                profile.root_model_class.class_name,
                profile.architecture,
                profile.model_type,
                profile.speculative_mode,
                profile.protocol_version,
                profile.transfer_scope,
            )
            for existing_profile in profile_keys.setdefault(key, []):
                if profile.runtime_constraints.overlaps(existing_profile.runtime_constraints):
                    raise ValueError(
                        "Duplicate post-transform profile for "
                        f"{profile.root_model_class.class_name}/{profile.architecture}/"
                        f"{profile.model_type}/{profile.speculative_mode or 'target-only'}/"
                        f"v{profile.protocol_version}/{profile.transfer_scope.value}: "
                        "runtime constraints overlap"
                    )
            profile_keys[key].append(profile)

    def qualify(
        self,
        *,
        root_model_class: type[nn.Module],
        architecture: str | None,
        model_type: str | None,
        speculative_mode: str | None,
        protocol_version: int,
        transfer_scope: PostTransformTransferScope,
        enabled_features: frozenset[PostTransformFeature] = frozenset(),
        runtime_config: PostTransformRuntimeConfig | None = None,
    ) -> PostTransformQualificationDecision:
        """Match a receiver request against the exact qualified profile set.

        Args:
            root_model_class: Exact constructed root model class.
            architecture: Canonical architecture from the resolved model config.
            model_type: Canonical Hugging Face model type.
            speculative_mode: Canonical speculative decoding mode, or `None`
                for target-only loading.
            protocol_version: Post-transform transfer protocol version.
            transfer_scope: Component represented by the transfer.
            enabled_features: Optional lifecycle features active for this load.
            runtime_config: Resolved dtype, quantization, backend, topology, and
                model-feature dimensions for the concrete load.

        Returns:
            A structured qualification decision and the matching profile, when
            one exists.
        """

        model_profiles = tuple(
            profile
            for profile in self.profiles
            if profile.root_model_class.matches(root_model_class)
        )
        if not model_profiles:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.ROOT_MODEL_CLASS_NOT_REGISTERED
            )

        architecture_profiles = tuple(
            profile for profile in model_profiles if profile.architecture == architecture
        )
        if not architecture_profiles:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.ARCHITECTURE_NOT_REGISTERED
            )

        model_type_profiles = tuple(
            profile for profile in architecture_profiles if profile.model_type == model_type
        )
        if not model_type_profiles:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.MODEL_TYPE_NOT_REGISTERED
            )

        speculative_mode_profiles = tuple(
            profile
            for profile in model_type_profiles
            if profile.speculative_mode == speculative_mode
        )
        if not speculative_mode_profiles:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.SPECULATIVE_MODE_NOT_REGISTERED
            )

        protocol_profiles = tuple(
            profile
            for profile in speculative_mode_profiles
            if profile.protocol_version == protocol_version
        )
        if not protocol_profiles:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.PROTOCOL_NOT_REGISTERED
            )

        scope_profiles = tuple(
            profile for profile in protocol_profiles if profile.transfer_scope is transfer_scope
        )
        if not scope_profiles:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.TRANSFER_SCOPE_NOT_REGISTERED
            )

        runtime_matches = []
        runtime_mismatches = []
        for profile in scope_profiles:
            unsupported_runtime_dimensions = profile.runtime_constraints.unsupported_dimensions(
                runtime_config
            )
            if unsupported_runtime_dimensions:
                runtime_mismatches.append((profile, unsupported_runtime_dimensions))
            else:
                runtime_matches.append(profile)
        if not runtime_matches:
            profile, unsupported_runtime_dimensions = min(
                runtime_mismatches, key=lambda item: len(item[1])
            )
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.RUNTIME_CONFIG_NOT_SUPPORTED,
                profile=profile,
                unsupported_runtime_dimensions=unsupported_runtime_dimensions,
            )

        profile = runtime_matches[0]
        unsupported_features = frozenset(enabled_features) - profile.supported_features
        if unsupported_features:
            return PostTransformQualificationDecision(
                PostTransformQualificationReason.FEATURE_NOT_SUPPORTED,
                profile=profile,
                unsupported_features=unsupported_features,
            )

        return PostTransformQualificationDecision(
            PostTransformQualificationReason.QUALIFIED, profile=profile
        )


# Stable contract for the unquantized Qwen3.5 MoE vision-language root: the
# dense Qwen3.5 vision-language contract (vision tower, gated-delta-net and
# gated full-attention tensors, Q/K norm state, complete-model receiver
# finalization) with the MLP replaced by a sparse block. The block holds the
# replicated router and `shared_expert_gate` weights, a fused `gate_up_proj`
# shared expert, and CUTLASS routed-expert tensors (`w3_w1_weight` with the up
# projection before the gate projection, and `w2_weight`) partitioned by MoE TP
# or EP. At TP 4, the mixed MoE TP 2 x MoE EP 2 partition uses both. With more TP
# ranks than KV heads, consecutive ranks hold the same KV head's K and V
# projection rows. Routed expert layouts differ per MoE implementation, so
# another implementation needs its own ID.
QWEN3_5_MOE_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1 = (
    "trtllm-qwen3_5-moe-vl-cutlass-complete-layout-v1"
)
# Stable contract for the unquantized Qwen4Exp vision-language root, as the
# Qwen3.8-Flash-Next and Qwen4-35B-A3B checkpoints load it:
# - the fused-QKV tensors of the Qwen3-VL vision tower;
# - in each Gated DeltaNet layer, the input projections in their dense per-rank
#   `[Q|K|V|Z]` and `[b|a]` row order, a rank-interleaved `conv1d` weight, and
#   fp32 `A_log` and `dt_bias`;
# - in each full-attention layer, an output-gated fused `qkv_proj` with Q/K norm
#   state, and the replicated QSA indexer (`index_qk_proj`, `q_layernorm` and
#   `k_layernorm`);
# - in each layer, the replicated router and `shared_expert_gate` weights, a
#   fused `gate_up_proj` shared expert, and CUTLASS routed-expert tensors
#   (`w3_w1_weight` with the up projection before the gate projection, and
#   `w2_weight`) partitioned by MoE TP, MoE EP, or both at TP 4;
# - in each layer, two hyper-connection blocks. Each holds its down rows, its
#   injection rows and zero padding in `input_mix_weight_down_block_inject`,
#   aligned to 16 rows. The final mixer keeps `input_mix_weight_down`;
# - the PLE side path: its projections, norms and `conv1d`, and the n-gram table
#   split by rows over the TP ranks. The config sets its hash buffers, which
#   are not transferred.
# Complete-model receiver finalization rebuilds only the fused Gated DeltaNet
# in-projection. Routed expert layouts differ per MoE implementation, so
# another implementation needs its own ID.
QWEN4_EXP_VL_CUTLASS_POST_TRANSFORM_LAYOUT_ABI_V1 = "trtllm-qwen4-exp-vl-cutlass-complete-layout-v1"
