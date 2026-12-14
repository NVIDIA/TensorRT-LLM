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

import functools
import math
import os
import weakref
from typing import Dict, Optional, cast

import torch
import triton
import triton.language as tl
from torch import nn

import tensorrt_llm.quantization.utils.fp8_utils as fp8_utils
from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.utils.fp4_utils import NVFP4_SF_VEC_SIZE

from ..attention_backend import (
    AttentionForwardArgs,
    AttentionInputType,
    AttentionMetadata,
    FlashInferAttentionMetadata,
    TrtllmAttention,
    TrtllmAttentionMetadata,
)
from ..attention_backend.interface import (
    AttentionBackend,
    PositionalEmbeddingParams,
    PredefinedAttentionMask,
)
from ..attention_backend.sparse.hooks import get_sparse_mla_hooks
from ..attention_backend.utils import create_attention
from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, IS_CUTLASS_DSL_RUBIN_AVAILABLE
from ..distributed import AllReduceParams
from ..model_config import ModelConfig
from ..pyexecutor.breakable_cuda_graph import eager_on_graph
from ..ugpu.policy import UgpuExecutionPlanner, UgpuPolicy
from ..ugpu.runtime import UgpuRuntime
from ..utils import (
    AuxStreamType,
    Fp4QuantizedTensor,
    compute_swizzled_sf_shape,
    maybe_compiled_copy_,
)
from . import k3_ctx_host_trim as _host_trim
from . import mla_ctx_absorb
from .attention import (
    _helix_cp_allgather_input,
    _helix_cp_output_projection,
    _helix_post_process,
    _helix_zero_kv_mask,
    extract_extra_attrs,
)
from .linear import Linear, TensorParallelMode, is_static_nvfp4_input_eligible
from .mla_fp8_q_absorb import mla_fp8_q_absorb_nope
from .multi_stream_utils import maybe_execute_in_parallel
from .rms_norm import RMSNorm
from .rotary_embedding import RotaryEmbedding


@triton.jit(do_not_specialize=["num_tokens"])
def _mla_context_k_kernel(
    k_nope_ptr,
    k_pe_ptr,
    k_ptr,
    num_tokens,
    k_nope_token_stride,
    k_nope_head_stride,
    k_pe_token_stride,
    NUM_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    """One (token block, head) tile: k[t, h] = [k_nope[t, h], k_pe[t]]."""
    tokens = tl.program_id(0) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    head = tl.program_id(1)
    mask = tokens[:, None] < num_tokens
    tokens = tokens.to(tl.int64)
    nope_cols = tl.arange(0, NOPE_DIM)
    rope_cols = tl.arange(0, ROPE_DIM)
    k_nope = tl.load(
        k_nope_ptr
        + tokens[:, None] * k_nope_token_stride
        + head * k_nope_head_stride
        + nope_cols[None, :],
        mask=mask,
    )
    k_pe = tl.load(k_pe_ptr + tokens[:, None] * k_pe_token_stride + rope_cols[None, :], mask=mask)
    k_row = k_ptr + (tokens[:, None] * NUM_HEADS + head) * (NOPE_DIM + ROPE_DIM)
    tl.store(k_row + nope_cols[None, :], k_nope, mask=mask)
    tl.store(k_row + NOPE_DIM + rope_cols[None, :], k_pe, mask=mask)


def mla_context_k(k_nope: torch.Tensor, k_pe: torch.Tensor) -> torch.Tensor:
    """Build context-attention K: each head's k_nope followed by the shared k_pe.

    Args:
        k_nope: [num_tokens, num_heads, nope_dim]; the token and head strides may
            be anything (e.g. the K half of kv_b_proj's output).
        k_pe: [num_tokens, rope_dim] or [num_tokens, 1, rope_dim], shared by all
            heads; the token stride may be anything (e.g. a latent-cache row).
    Returns:
        [num_tokens, num_heads, nope_dim + rope_dim], contiguous; the same values
        as torch.cat((k_nope, k_pe expanded over heads), dim=-1).

    The kernel copies whole head rows; torch.cat over the strided, broadcast
    inputs runs several times slower on long cached contexts.
    """
    num_tokens, num_heads, nope_dim = k_nope.shape
    rope_dim = k_pe.shape[-1]
    k_pe = k_pe.reshape(num_tokens, rope_dim) if k_pe.dim() == 3 else k_pe
    supported = (
        k_nope.stride(-1) == 1
        and k_pe.stride(-1) == 1
        and triton.next_power_of_2(nope_dim) == nope_dim
        and triton.next_power_of_2(rope_dim) == rope_dim
    )
    if not supported:
        return torch.cat((k_nope, k_pe.unsqueeze(1).expand(-1, num_heads, -1)), dim=-1)
    k = k_nope.new_empty(num_tokens, num_heads, nope_dim + rope_dim)
    if num_tokens == 0:
        return k
    block_tokens = 32
    _mla_context_k_kernel[(triton.cdiv(num_tokens, block_tokens), num_heads)](
        k_nope,
        k_pe,
        k,
        num_tokens,
        k_nope.stride(0),
        k_nope.stride(1),
        k_pe.stride(0),
        NUM_HEADS=num_heads,
        NOPE_DIM=nope_dim,
        ROPE_DIM=rope_dim,
        BLOCK_TOKENS=block_tokens,
        num_warps=4,
    )
    return k


def _slice_hidden_states_to_num_tokens(hidden_states, num_tokens: int):
    """Drop CUDA-graph padding by slicing hidden_states to num_tokens rows.

    For a plain tensor this is the usual row slice. For an Fp4QuantizedTensor
    (produced when the previous layer's boundary fusion pre-quantized this
    layer's input) the slice must act on the packed FP4 form:
      - fp4_tensor: row-major [m, k//2], so [:num_tokens] is a plain row slice;
      - scaling_factor: 1D swizzled buffer of padUp(m,128)*padUp(cols,4). NVFP4
        quant is per-row independent and the swizzle is laid out in independent
        128-row tiles, so the leading padUp(num_tokens,128)*padUp(cols,4) bytes
        are exactly the scale factors for the first num_tokens rows (verified by
        tests/unittest/_torch/modules/test_fp4_num_tokens_slice.py).
      - unquantized_hidden_states (when present): plain row slice.
    """
    if not isinstance(hidden_states, Fp4QuantizedTensor):
        return hidden_states[:num_tokens, ...]

    fp4 = hidden_states.fp4_tensor
    if fp4.shape[0] == num_tokens:
        return hidden_states
    if not hidden_states.is_sf_swizzled:
        raise ValueError(
            "_slice_hidden_states_to_num_tokens only supports swizzled FP4 scaling factors"
        )
    sf = hidden_states.scaling_factor
    sf_cols = fp4.shape[-1] * 2 // NVFP4_SF_VEC_SIZE
    padded_rows, padded_cols = compute_swizzled_sf_shape(num_tokens, sf_cols)
    sf_len = padded_rows * padded_cols
    sliced_unquant = (
        hidden_states.unquantized_hidden_states[:num_tokens]
        if hidden_states.unquantized_hidden_states is not None
        else None
    )
    return Fp4QuantizedTensor(
        fp4_tensor=fp4[:num_tokens].contiguous(),
        scaling_factor=sf.view(-1)[:sf_len].contiguous(),
        is_sf_swizzled=True,
        unquantized_hidden_states=sliced_unquant,
    )


def _extract_mla_extra_attrs(layer_idx: str):
    metadata, mla_layer = extract_extra_attrs(layer_idx, "mla")
    assert isinstance(mla_layer, MLA), "MLA layer must be a subclass of MLA or an instance of MLA"
    return metadata, mla_layer


def create_mla_outputs_impl(hidden_states: torch.Tensor, layer_idx: str) -> torch.Tensor:
    metadata, mla_layer = _extract_mla_extra_attrs(layer_idx)
    outputs = mla_layer._create_outputs(hidden_states, metadata)
    if len(outputs) != 1:
        raise RuntimeError("MLA custom ops require exactly one output tensor.")
    return outputs[0]


@torch.library.custom_op("trtllm::create_mla_outputs", mutates_args=())
def create_mla_outputs(hidden_states: torch.Tensor, layer_idx: str) -> torch.Tensor:
    return create_mla_outputs_impl(hidden_states, layer_idx)


@create_mla_outputs.register_fake
def _create_mla_outputs_fake(hidden_states: torch.Tensor, layer_idx: str) -> torch.Tensor:
    return create_mla_outputs_impl(hidden_states, layer_idx)


@torch.library.custom_op(
    "trtllm::mla_custom_op_inplace",
    mutates_args=("output",),
)
def mla_custom_op_inplace(
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    layer_idx: str,
    output: torch.Tensor,
    latent_cache_gen: Optional[torch.Tensor],
    hidden_states_fp4: Optional[torch.Tensor] = None,
    hidden_states_sf: Optional[torch.Tensor] = None,
) -> None:
    metadata, mla_layer = _extract_mla_extra_attrs(layer_idx)
    if hidden_states_fp4 is not None or hidden_states_sf is not None:
        assert hidden_states_fp4 is not None and hidden_states_sf is not None, (
            "hidden_states_fp4 and hidden_states_sf must be passed together"
        )
        hidden_states = Fp4QuantizedTensor(
            fp4_tensor=hidden_states_fp4,
            scaling_factor=hidden_states_sf,
            unquantized_hidden_states=hidden_states,
        )
    mla_layer.forward_impl(
        position_ids,
        hidden_states,
        metadata,
        attn_output=[output],
        latent_cache_gen=latent_cache_gen,
    )


maybe_bcg_mla_custom_op_inplace = eager_on_graph(mla_custom_op_inplace)


def _is_cute_dsl_fp8_bmm_available(sm_version: Optional[int] = None) -> bool:
    if sm_version is None:
        sm_version = get_sm_version()
    if sm_version == 107:
        return IS_CUTLASS_DSL_RUBIN_AVAILABLE
    return sm_version in (100, 103) and IS_CUTLASS_DSL_AVAILABLE


def _cute_dsl_fp8_bmm_out(
    mat1_fp8: torch.Tensor,
    mat2_fp8: torch.Tensor,
    mat1_scale: torch.Tensor,
    mat2_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    sm_version = get_sm_version()
    if sm_version == 107:
        torch.ops.trtllm.cute_dsl_fp8_bmm_rubin(mat1_fp8, mat2_fp8, mat1_scale, mat2_scale, out)
    elif sm_version in (100, 103):
        torch.ops.trtllm.cute_dsl_fp8_bmm_blackwell(mat1_fp8, mat2_fp8, mat1_scale, mat2_scale, out)
    else:
        raise NotImplementedError(
            f"CuTe DSL FP8 block-scaled BMM is not available on SM{sm_version}"
        )


def fp8_block_scaling_bmm_out(
    mat1: torch.Tensor,
    mat2_fp8: torch.Tensor,
    mat2_scale: torch.Tensor,
    out: torch.Tensor,
    mat2_dequant: Optional[torch.Tensor] = None,
    use_cute_dsl_blockscaling_bmm: bool = False,
) -> torch.Tensor:
    sm_version = get_sm_version()
    if sm_version == 90 or sm_version == 89:
        mat1_fp8, mat1_scale = torch.ops.trtllm.fp8_batched_quantize_1x128_permute102(mat1)

        output = out.new_empty(out.shape, dtype=out.dtype, device=out.device)
        torch.ops.trtllm.fp8_block_scaling_bmm_out(
            mat1_fp8, mat2_fp8, mat1_scale, mat2_scale, output
        )
        out.copy_(output)
    elif sm_version == 120:
        mat1_fp8, mat1_scale = fp8_utils.per_token_quant_and_transform(mat1, need_permute102=True)
        output = out.new_empty(out.shape, dtype=out.dtype, device=out.device)
        torch.ops.trtllm.fp8_block_scaling_bmm_out(
            mat1_fp8, mat2_fp8, mat1_scale, mat2_scale, output
        )
        out.copy_(output)
    elif is_sm_100f(sm_version):
        if use_cute_dsl_blockscaling_bmm:
            mat1_fp8, mat1_scale = torch.ops.trtllm.fp8_batched_quantize_1x128_permute102(mat1)
            _cute_dsl_fp8_bmm_out(mat1_fp8, mat2_fp8, mat1_scale, mat2_scale, out)
            mat1_scale = None
        else:
            torch.bmm(mat1.transpose(0, 1), mat2_dequant.transpose(1, 2), out=out)
    else:
        raise NotImplementedError(f"SM{sm_version} is not supported")


# Below this many attended KV tokens per context batch (cached prefix plus new
# tokens), the split-K path's fixed cost (extra FP8 quantize launches) outweighs
# what it saves on building per-head K/V, so FP8-KV chunked prefill keeps the
# default path. Tuned for one K3 MLA layer.
_K3_SPLIT_K_CONTEXT_MIN_KV_TOKENS = 6144
# A/B switch: TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT=0 keeps every FP8-KV chunked prefill on the
# default path (and skips the split-K kernel compile).
_K3_SPLIT_K_CONTEXT_ENABLED = os.environ.get("TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT", "1") != "0"
# Opt-in: TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT_SM100=1 runs FP8-KV chunked prefill on the
# CuTe DSL split-K context FMHA on SM100/SM103, where the kernel above is unavailable.
# TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT=0 turns it off too. Its break-even, measured on
# GB300, is lower than the kernel above.
_K3_SPLIT_K_CONTEXT_SM100_ENABLED = (
    os.environ.get("TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT_SM100", "0") == "1"
)
_K3_SPLIT_K_CONTEXT_SM100_MIN_KV_TOKENS = 4096


def _k3_split_k_context_worthwhile(attn_metadata: TrtllmAttentionMetadata) -> bool:
    return (
        attn_metadata.num_ctx_cached_tokens + attn_metadata.num_ctx_tokens
        >= _K3_SPLIT_K_CONTEXT_MIN_KV_TOKENS
    )


@functools.cache
def _fp8_unit_scale(device: torch.device) -> torch.Tensor:
    return torch.ones((), dtype=torch.float32, device=device)


@functools.cache
def _warmup_k3_split_k_context_fmha(num_heads: int, device_index: int) -> None:
    """JIT-compile both Rubin K3 split-K context FMHA variants before serving.

    The kernel compiles on first launch, and engine warmup batches do not carry a
    cached prefix, so without this the first prefix-carrying requests stall each
    worker while it compiles. Chunked prefill launches the prefix partitions
    non-causal with int64 KV offsets and the new-token partition causal with int32
    offsets; compile exactly those two variants.
    """
    device = torch.device("cuda", device_index)
    tokens = 128
    fp8 = torch.float8_e4m3fn
    q = torch.zeros(tokens, num_heads, 192, dtype=fp8, device=device)
    k_nope = torch.zeros(tokens, num_heads, 128, dtype=fp8, device=device)
    k_pe = torch.zeros(tokens, 1, 64, dtype=fp8, device=device)
    v = torch.zeros(tokens, num_heads, 128, dtype=fp8, device=device)
    output = torch.empty(tokens, num_heads, 128, dtype=torch.bfloat16, device=device)
    stats = torch.empty(tokens, num_heads, 2, dtype=torch.float32, device=device)
    cu_q = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    # merge_op 2 copies the partition into the output; 1 merges with it.
    for is_causal, cu_kv_dtype, merge in ((False, torch.int64, 2), (True, torch.int32, 1)):
        torch.ops.trtllm.cute_dsl_k3_context_fmha_rubin(
            q,
            k_nope,
            k_pe,
            v,
            output,
            cu_q,
            cu_q.to(cu_kv_dtype),
            stats,
            torch.full((1,), merge, dtype=torch.int64, device=device),
            tokens,
            tokens,
            1.0,
            is_causal,
        )


class MLA(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        predicted_tokens_per_seq: int,
        max_position_embeddings: int,
        bias: bool,
        aux_stream_dict: Optional[Dict[AuxStreamType, torch.cuda.Stream]] = None,
        pos_embd_params: Optional[PositionalEmbeddingParams] = None,
        layer_idx: Optional[int] = None,
        dtype: torch.dtype = None,
        dense_bias: Optional[bool] = None,
        config: Optional[ModelConfig] = None,
        mapping_with_cp: Optional[Mapping] = None,
        reduce_output: bool = True,
        num_groups: int = 1,
        o_lora_rank: int = 1024,
        fuse_qkv_a_proj: bool = True,
        rms_norm_eps: Optional[float] = None,
        enable_ugpu_bf16_linear: bool = False,
        flashinfer_mla_backend: Optional[str] = None,
    ) -> None:
        """
        Initialize the MLA module.

        Args:
            hidden_size (int): The size of the hidden dimension.
            num_attention_heads (int): The number of attention heads.
            num_key_value_heads (int): The number of key value heads.
            qk_nope_head_dim (int): The dimension of the query and key without Rope.
            qk_rope_head_dim (int): The dimension of the Rope of query and key.
            v_head_dim (int): The dimension of the value.
            q_lora_rank (int): The dimension of the compressed query.
            kv_lora_rank (int): The dimension of the compressed key and value.
            predicted_tokens_per_seq (int): The number of predicted tokens per sequence.
            max_position_embeddings (int): The maximum position embeddings.
            bias (bool): Whether to use bias in the linear layers.
            aux_stream_dict (Optional[Dict[AuxStreamType, torch.cuda.Stream]]): Auxiliary
                CUDA streams by role.
            pos_embd_params (PositionalEmbeddingParams): The positional embedding parameters.
            layer_idx (int): The layer index.
            dtype (torch.dtype): The data type.
            dense_bias (bool): Whether to use bias in the output projection layer.
            config (ModelConfig): The model configuration.
            num_groups (int): The number of groups.
            o_lora_rank (int): The dimension of the compressed output.
            fuse_qkv_a_proj (bool): Whether q_a and kv_a share one fused
                projection. Set to ``False`` for checkpoints that store a
                separate ``q_a_proj``.
            rms_norm_eps (Optional[float]): Override the RMSNorm epsilon from
                the pretrained config. If neither source provides a value
                (e.g. config.pretrained_config is None), falls back to 1e-6.
            enable_ugpu_bf16_linear (bool): Enable localized BF16 MLA projections.
            flashinfer_mla_backend (Optional[str]): Generation backend for the
                FlashInfer/TRTLLM-Gen MLA dispatcher. ``None`` preserves the
                attention backend default.
        """
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_idx_str = str(layer_idx)
        self.dtype = dtype
        self._weights_transformed = False

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.predicted_tokens_per_seq = predicted_tokens_per_seq
        self.max_position_embeddings = max_position_embeddings
        self.pos_embd_params = pos_embd_params
        self.dense_bias = dense_bias
        self.num_groups = num_groups
        self.o_lora_rank = o_lora_rank
        self.fuse_qkv_a_proj = fuse_qkv_a_proj
        if dense_bias is None:
            self.dense_bias = bias

        if self.q_lora_rank is None:
            self.q_lora_rank = hidden_size
            self.is_lite = True
        else:
            self.is_lite = False

        assert pos_embd_params is not None, "pos_embd_params must be provided in MLA"

        self.register_to_config = False
        if config is not None:
            if "mla_layers" not in config.extra_attrs:
                config.extra_attrs["mla_layers"] = {}
            suffix = 0
            # ``layer_idx`` is local to an attention stack, while this registry is shared
            # by target and draft modules in one-model speculative decoding. Keep the first
            # registration under ``"<layer_idx>"`` and suffix later collisions as
            # ``"<layer_idx>_<n>"`` so custom ops resolve the originating module without
            # overwriting another stack's weak reference.
            while self.layer_idx_str in config.extra_attrs["mla_layers"]:
                self.layer_idx_str = str(layer_idx) + f"_{suffix}"
                suffix += 1
            config.extra_attrs["mla_layers"][self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True

        config = config or ModelConfig()
        sparse_attn_cfg = config.sparse_attention_config
        sparse_params = (
            sparse_attn_cfg.to_sparse_params(
                pretrained_config=config.pretrained_config,
                layer_idx=self.layer_idx,
            )
            if sparse_attn_cfg is not None
            else None
        )
        self.sparse_params = sparse_params
        self.sparse_attn_hooks = get_sparse_mla_hooks(self)
        if self.sparse_attn_hooks and not fuse_qkv_a_proj:
            # forward_dsa_proj assumes the fused [q_a | kv_a | k_pe]
            # projection layout; the separate q_a_proj layout (Kimi K3 MLA)
            # is not wired into the sparse MLA paths.
            raise NotImplementedError(
                "Sparse MLA requires "
                "fuse_qkv_a_proj=True; the separate q_a_proj layout is not "
                "supported with sparse MLA."
            )

        # Fold the residual-less q_a_layernorm -> q_b_proj NVFP4 input
        # quantization into one fused RMSNorm + FP4-quantize kernel. Resolve
        # lazily because q_b_proj.input_scale is finalized after weight loading.
        self._qa_fused_scale = None

        # tensor parallel
        if mapping_with_cp is not None:
            logger.warning_once(
                "[MLA::__init__] Overriding mapping with CP detected.",
                key="mla_init_mapping_with_cp",
            )
            self.mapping = mapping_with_cp
        else:
            self.mapping = config.mapping
        tp_size = self.mapping.tp_size
        pp_size = self.mapping.pp_size
        cp_size = self.mapping.cp_size
        dp_size = 1
        if self.mapping.enable_attention_dp:
            dp_size = tp_size
            tp_size = 1
        if self.mapping.has_cp_ulysses():
            raise NotImplementedError("MLA doesn't support CP Ulysses yet")
        if self.mapping.cp_size > 1:
            assert self.mapping.has_cp_helix(), (
                f"CP type must be HELIX for MLA, but got {self.mapping.cp_config['cp_type']}."
            )

        mapping = Mapping(
            world_size=pp_size * dp_size * tp_size * cp_size,
            tp_size=tp_size,
            pp_size=pp_size * dp_size,
            cp_size=cp_size,
            cp_config=self.mapping.cp_config,
            rank=self.mapping.rank,
            gpus_per_node=self.mapping.gpus_per_node,
            enable_attention_dp=self.mapping.enable_attention_dp,
        )

        assert self.num_heads % (tp_size * cp_size) == 0
        self.num_heads_tp = self.num_heads // tp_size
        self.num_heads_tp_cp = self.num_heads_tp // cp_size
        self.num_key_value_heads_tp = (self.num_key_value_heads + tp_size - 1) // tp_size

        if rms_norm_eps is None:
            rms_norm_eps = getattr(config.pretrained_config, "rms_norm_eps", None)
        if rms_norm_eps is None:
            # No explicit value and pretrained_config is None or lacks
            # rms_norm_eps (e.g. unit tests constructing MLA directly):
            # keep the historical default.
            rms_norm_eps = 1e-6
        quant_config = config.get_quant_config()
        self.quant_config = quant_config
        # Construction settings used by sparse module hooks.
        self.rms_norm_eps = rms_norm_eps
        self.reduce_output = reduce_output
        self.skip_create_weights_in_init = config.skip_create_weights_in_init
        self.allreduce_strategy = config.allreduce_strategy
        self.force_dynamic_quantization = config.force_dynamic_quantization
        self.num_hidden_layers = getattr(config.pretrained_config, "num_hidden_layers", None)
        self.pp_mapping = config.mapping

        self.use_cute_dsl_blockscaling_mm = config.use_cute_dsl_blockscaling_mm
        self.use_cute_dsl_blockscaling_bmm = config.use_cute_dsl_blockscaling_bmm
        self.use_cute_dsl_bf16_bmm = config.use_cute_dsl_bf16_bmm
        self.use_cute_dsl_bf16_gemm = config.use_cute_dsl_bf16_gemm
        # Set by NoPE subclasses (identity Q rotation): with an FP8 KV cache the
        # absorbed-generation FP8 query is produced by one kernel
        # (``mla_fp8_q_absorb_nope``) and the RoPE kernel only appends the KV.
        self.fp8_nope_q_absorb = False
        self._fp8_q_unit_scale: Optional[torch.Tensor] = None
        ugpu_policy = config.extra_attrs.get("ugpu_policy")
        self._ugpu_policy = ugpu_policy if ugpu_policy is not None else UgpuPolicy()
        self.enable_ugpu_bf16_linear = enable_ugpu_bf16_linear
        self._ugpu_runtime: Optional[UgpuRuntime] = None
        self._ugpu_k_b_proj_trans_shards: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._ugpu_v_b_proj_shards: Optional[tuple[torch.Tensor, torch.Tensor]] = None

        if not self.is_lite:
            kv_a_out_features = self.kv_lora_rank + self.qk_rope_head_dim
            if self.fuse_qkv_a_proj:
                kv_a_out_features += self.q_lora_rank
            self.kv_a_proj_with_mqa = Linear(
                hidden_size,
                kv_a_out_features,
                bias=bias,
                dtype=dtype,
                quant_config=quant_config,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                use_custom_cublas_mm=True,
                force_dynamic_quantization=config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
            )

            if not self.fuse_qkv_a_proj:
                self.q_a_proj = Linear(
                    hidden_size,
                    self.q_lora_rank,
                    bias=bias,
                    dtype=dtype,
                    quant_config=quant_config,
                    skip_create_weights_in_init=config.skip_create_weights_in_init,
                    use_custom_cublas_mm=True,
                    force_dynamic_quantization=config.force_dynamic_quantization,
                    use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                    use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
                )

            self.q_a_layernorm = RMSNorm(
                hidden_size=self.q_lora_rank, eps=rms_norm_eps, dtype=dtype
            )

            self.q_b_proj = Linear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=bias,
                dtype=dtype,
                mapping=mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                quant_config=quant_config,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                allreduce_strategy=config.allreduce_strategy,
                force_dynamic_quantization=config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
                enable_ugpu_bf16_linear=enable_ugpu_bf16_linear,
                ugpu_policy=self._ugpu_policy,
            )
        else:
            self.kv_a_proj_with_mqa = Linear(
                hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=bias,
                dtype=dtype,
                quant_config=quant_config,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                use_custom_cublas_mm=True,
                force_dynamic_quantization=config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
            )

            self.q_proj = Linear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=bias,
                dtype=dtype,
                mapping=mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                quant_config=quant_config,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                allreduce_strategy=config.allreduce_strategy,
                force_dynamic_quantization=config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
                enable_ugpu_bf16_linear=enable_ugpu_bf16_linear,
                ugpu_policy=self._ugpu_policy,
            )
            self.q_b_proj = self.q_proj

        mapping_o = Mapping(
            world_size=pp_size * dp_size * tp_size * cp_size,
            tp_size=tp_size * cp_size,
            pp_size=pp_size * dp_size,
            cp_size=1,
            rank=self.mapping.rank,
            gpus_per_node=self.mapping.gpus_per_node,
            enable_attention_dp=self.mapping.enable_attention_dp,
        )
        self.mapping_o = mapping_o

        def yarn_get_mscale(scale=1, mscale=1):
            if scale <= 1:
                return 1.0
            return 0.1 * mscale * math.log(scale) + 1.0

        mscale_all_dim = pos_embd_params.rope.mscale_all_dim
        scaling_factor = pos_embd_params.rope.scale
        mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
        q_scaling = 1.0 / (mscale * mscale)

        self.aux_stream_dict = aux_stream_dict or {}
        self.aux_stream = self.aux_stream_dict.get(AuxStreamType.Attention)
        mqa_aux_stream = (
            self.sparse_attn_hooks.get_mqa_aux_stream(self)
            if self.sparse_attn_hooks is not None
            else self.aux_stream
        )
        self.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
        need_absorption = self.sparse_attn_hooks is None or self.sparse_attn_hooks.need_absorption
        if need_absorption:
            self.kv_a_layernorm = RMSNorm(
                hidden_size=self.kv_lora_rank, dtype=dtype, eps=rms_norm_eps
            )
            self.kv_b_proj = Linear(
                self.kv_lora_rank,
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                bias=bias,
                dtype=dtype,
                mapping=mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                quant_config=quant_config,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                allreduce_strategy=config.allreduce_strategy,
                force_dynamic_quantization=config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
                enable_ugpu_bf16_linear=enable_ugpu_bf16_linear,
                ugpu_policy=self._ugpu_policy,
            )
            self.v_b_proj = nn.Parameter(
                torch.empty(
                    (self.num_heads_tp_cp, self.v_head_dim, self.kv_lora_rank),
                    dtype=dtype,
                ),
                requires_grad=False,
            )

        self.mqa = create_attention(
            config.attn_backend,
            self.layer_idx,
            self.num_heads_tp,
            head_dim=self.kv_lora_rank + self.qk_rope_head_dim,
            num_kv_heads=1,
            pos_embd_params=self.pos_embd_params,
            quant_config=quant_config,
            q_scaling=q_scaling,
            is_mla_enable=True,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            hidden_size=self.hidden_size,
            predicted_tokens_per_seq=self.predicted_tokens_per_seq,
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            v_head_dim=self.kv_lora_rank,
            sparse_params=self.sparse_params,
            dtype=dtype,
            aux_stream=mqa_aux_stream,
            rope_append=True,
            flashinfer_mla_backend=flashinfer_mla_backend,
        )
        if self.mqa is None:
            raise RuntimeError("MLA requires a non-null MQA attention backend")

        if self.sparse_attn_hooks is not None:
            self.sparse_attn_hooks.initialize(self)

        create_dense_mha = self.sparse_attn_hooks is None or self.sparse_attn_hooks.need_dense_mha
        if create_dense_mha:
            mha_sparse_params = self.sparse_params if self.sparse_attn_hooks is None else None
            self.mha = create_attention(
                config.attn_backend,
                self.layer_idx,
                self.num_heads_tp,
                head_dim=self.qk_head_dim,
                num_kv_heads=self.num_key_value_heads_tp,
                pos_embd_params=self.pos_embd_params,
                quant_config=quant_config,
                q_scaling=q_scaling,
                is_mla_enable=True,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                qk_nope_head_dim=self.qk_nope_head_dim,
                qk_rope_head_dim=self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                predicted_tokens_per_seq=self.predicted_tokens_per_seq,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                sparse_params=mha_sparse_params,
            )
        else:
            self.mha = None

        need_default_o_proj = (
            self.sparse_attn_hooks is None or self.sparse_attn_hooks.need_default_o_proj
        )
        if need_default_o_proj:
            self.o_proj = Linear(
                self.num_key_value_heads * self.v_head_dim,
                self.hidden_size,
                bias=self.dense_bias,
                dtype=dtype,
                mapping=mapping_o,
                tensor_parallel_mode=TensorParallelMode.ROW,
                quant_config=quant_config,
                skip_create_weights_in_init=config.skip_create_weights_in_init,
                reduce_output=reduce_output,
                allreduce_strategy=config.allreduce_strategy,
                force_dynamic_quantization=config.force_dynamic_quantization,
                use_cute_dsl_blockscaling_mm=self.use_cute_dsl_blockscaling_mm,
                use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
                enable_ugpu_bf16_linear=enable_ugpu_bf16_linear,
                ugpu_policy=self._ugpu_policy,
            )
            self.attention_output_hidden_size = self.o_proj.in_features

        self.softmax_scale = 1.0 / (math.sqrt(self.qk_head_dim) * q_scaling)

        self.rope_fusion = self.mqa.support_fused_rope()
        self.rotary_emb = None
        self.apply_rotary_emb = not self.rope_fusion
        if self.apply_rotary_emb:
            self.rotary_emb = RotaryEmbedding(
                pos_embd_params.rope,
                head_dim=self.qk_rope_head_dim,
                is_neox=pos_embd_params.is_neox,
            )

        self.llama_4_scaling = False
        if hasattr(config.pretrained_config, "llama_4_scaling"):
            self.llama_4_scaling = True
            self.floor_scale = getattr(
                config.pretrained_config.llama_4_scaling,
                "original_max_position_embeddings",
                8192,
            )
            self.attn_scale = getattr(config.pretrained_config.llama_4_scaling, "beta", 0.1)

        if not config.skip_create_weights_in_init:
            self.create_weights()

    def create_weights(self):
        # self.mha/mqa has no weights but has states that are related to
        # quant_config, which could be modified after __init__.
        if self.mha is not None:
            self.mha.update_quant_config(self.quant_config)
        self.mqa.update_quant_config(self.quant_config)

        # Although we use FP8 MLA for context/generation phase, the output is still in BF16
        self.out_scale = None
        if self.sparse_attn_hooks is not None:
            self.sparse_attn_hooks.create_weights(self)
        if self.sparse_attn_hooks is not None and not self.sparse_attn_hooks.need_absorption:
            self._weights_transformed = False
            return

        # k_b_proj_trans's dtype must be consistent with self.kv_b_proj,
        # which can be modified after __init__
        has_fp8_block_scales = bool(
            self.kv_b_proj.quant_config
            and self.kv_b_proj.quant_config.quant_mode.has_fp8_block_scales()
        )
        mla_weight_dtype = torch.float8_e4m3fn if has_fp8_block_scales else self.dtype
        self.k_b_proj_trans = nn.Parameter(
            torch.empty(
                (self.num_heads_tp, self.kv_lora_rank, self.qk_nope_head_dim),
                dtype=mla_weight_dtype,
            ),
            requires_grad=False,
        )

        self.k_b_proj_trans_dequant = None
        self.v_b_proj_dequant = None
        if has_fp8_block_scales:
            self.k_b_proj_trans_scale = nn.Parameter(
                torch.empty(
                    (
                        self.num_heads_tp,
                        self.kv_lora_rank // 128,
                        self.qk_nope_head_dim // 128,
                    ),
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            # This parameter will view into self.kv_b_proj.weight_scale after loading weights.
            # For dummy weight initialization, this parameter is initialized with empty tensor.
            self.v_b_proj_scale = nn.Parameter(
                torch.empty(
                    (
                        self.num_heads_tp_cp,
                        self.v_head_dim // 128,
                        self.kv_lora_rank // 128,
                    ),
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            if is_sm_100f() and not self.use_cute_dsl_blockscaling_bmm:
                assert self.dtype == torch.bfloat16
                self.k_b_proj_trans_dequant = nn.Parameter(
                    torch.empty(
                        (self.num_heads_tp, self.kv_lora_rank, self.qk_nope_head_dim),
                        dtype=self.dtype,
                    ),
                    requires_grad=False,
                )
                self.v_b_proj_dequant = nn.Parameter(
                    torch.empty(
                        (self.num_heads_tp_cp, self.v_head_dim, self.kv_lora_rank),
                        dtype=self.dtype,
                    ),
                    requires_grad=False,
                )
        else:
            self.k_b_proj_trans_scale = None
            self.v_b_proj_scale = None
        self._ugpu_k_b_proj_trans_shards = None
        self._ugpu_v_b_proj_shards = None
        self._kvbproj_head_weights_cache = None
        self._weights_transformed = False

    def _bind_v_b_proj_weight(self, weight: torch.Tensor) -> None:
        """Bind the V absorption weight without retaining a released full weight."""
        plan = self.kv_b_proj.partition_plan
        if plan.enabled and plan.op_kind == "bf16_linear":
            weight = weight.clone(memory_format=torch.contiguous_format)
        self.v_b_proj = nn.Parameter(weight, requires_grad=False)

    def apply_rope(
        self,
        q: torch.Tensor,
        k_pe: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        q = q.view(-1, self.num_heads_tp, self.qk_head_dim)
        q_pe = q[..., self.qk_nope_head_dim :].reshape(
            -1, self.num_heads_tp * self.qk_rope_head_dim
        )
        q_pe, k_pe = self.rotary_emb(position_ids, [q_pe, k_pe])
        q[..., self.qk_nope_head_dim :] = q_pe.view(-1, self.num_heads_tp, self.qk_rope_head_dim)
        return k_pe

    def _attn_forward_gen(
        self,
        attn_backend: AttentionBackend,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        helix_v_up: bool = False,
        **kwargs,
    ):
        """Run generation attention; under Helix CP also exchange and combine partials.

        With ``helix_v_up`` the V up-projection of every head is applied to this
        rank's partial outputs before the all-to-all, so the result holds
        ``num_heads_tp_cp * v_head_dim`` values per token instead of latents.
        """
        if self.mapping.has_cp_helix():
            # partial_o: [num_tokens, num_heads_tp * kv_lora_rank]
            # softmax_stats: [num_tokens, num_heads_tp, 2]
            softmax_stats = torch.empty(
                (q.shape[0], self.num_heads_tp, 2), device=q.device, dtype=torch.float32
            )
            kwargs["softmax_stats_tensor"] = softmax_stats
            partial_o = attn_backend.forward(
                q,
                k,
                v,
                attn_metadata,
                forward_args=AttentionForwardArgs(**kwargs),
            )
            kv_lora_rank = partial_o.shape[-1] // self.num_heads_tp
            assert self.kv_lora_rank == kv_lora_rank

            helix_kv_bounds = getattr(attn_metadata, "helix_kv_bounds", None)
            if helix_kv_bounds is not None and getattr(
                attn_metadata, "_helix_spec_tokens_valid", False
            ):
                # Speculative verify groups: KV ownership is per-TOKEN. A rank
                # owning only the tail page of a group has zero visible KV for
                # the group's leading tokens while its per-sequence kv_len is
                # nonzero, so the per-sequence mask above misses those rows.
                # Their decode rows are fully masked with a finite sentinel,
                # making partial_o an average over (possibly uninitialized)
                # pool values; the combine multiplies by corr = 0 and
                # 0 * NaN would poison the token on every CP rank — sanitize
                # by the per-token bound instead.
                zero_kv_mask = helix_kv_bounds[: partial_o.shape[0]] == 0
            else:
                # MLA processes only the generation token slice here, so build
                # the mask from [num_contexts, num_seqs). Skip this expansion
                # when the more precise per-token bounds above are valid.
                zero_kv_mask = _helix_zero_kv_mask(
                    attn_metadata,
                    partial_o.shape[0],
                    seq_start=attn_metadata.num_contexts,
                    num_seqs=attn_metadata.num_generations,
                )
            value_dim = kv_lora_rank
            if helix_v_up:
                partial_o = self._helix_project_v_partials(partial_o)
                value_dim = self.v_head_dim
            return _helix_post_process(
                partial_o,
                softmax_stats,
                self.mapping,
                self.num_heads_tp_cp,
                value_dim,
                self.aux_stream,
                self.ln_events,
                zero_kv_mask=zero_kv_mask,
            )
        else:
            attn_output = attn_backend.forward(
                q,
                k,
                v,
                attn_metadata,
                forward_args=AttentionForwardArgs(**kwargs),
            )
            return attn_output

    def create_output(self, hidden_states: torch.Tensor, num_contexts: int):
        if isinstance(hidden_states, Fp4QuantizedTensor):
            assert hidden_states.unquantized_hidden_states is not None, (
                "MLA.create_output received an Fp4QuantizedTensor without a "
                "unquantized_hidden_states view; the producing fusion must use "
                "return_norm_out=True"
            )
            hidden_states = hidden_states.unquantized_hidden_states
        num_tokens = hidden_states.shape[0]
        return hidden_states.new_empty(
            [num_tokens, self.attention_output_hidden_size], dtype=hidden_states.dtype
        )

    def _create_outputs(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> list[torch.Tensor]:
        """Create the standard output and any algorithm-specific output buffers."""
        if self.sparse_attn_hooks is not None:
            outputs = self.sparse_attn_hooks.prepare_outputs(self, hidden_states, attn_metadata)
            if outputs is not None:
                return outputs
        return [self.create_output(hidden_states, attn_metadata.num_contexts)]

    def _attention_scaling(self, q, position_ids):
        def _get_attn_scale(position_ids: torch.Tensor) -> torch.Tensor:
            positions = position_ids.view(-1)
            floor = torch.floor((positions + 1.0) / self.floor_scale)
            attn_scale = torch.log(floor + 1.0) * self.attn_scale + 1.0
            return attn_scale.unsqueeze(-1)

        attn_scale = _get_attn_scale(position_ids)
        q = (q * attn_scale).to(q.dtype)
        return q

    def _resolve_qa_fused_scale(self):
        """Resolve whether q_a_layernorm can fuse q_b_proj NVFP4 input quantization."""
        if self._qa_fused_scale is not None:
            return self._qa_fused_scale if self._qa_fused_scale is not False else None
        eligible = False
        if (
            not self.is_lite
            and getattr(self, "q_a_layernorm", None) is not None
            and getattr(self, "q_b_proj", None) is not None
        ):
            qb = self.q_b_proj
            qa = self.q_a_layernorm
            if is_static_nvfp4_input_eligible(qb) and not qa.use_gemma and not qa.is_nvfp4:
                eligible = True
        if eligible:
            self.q_a_layernorm.is_nvfp4 = True
            self.q_a_layernorm.nvfp4_scale = qb.input_scale
        self._qa_fused_scale = qb.input_scale if eligible else False
        return self._qa_fused_scale if eligible else None

    def _q_a_layernorm_maybe_fused(self, q: torch.Tensor, return_norm_out: bool = False):
        """Apply q_a_layernorm and fuse static NVFP4 input quantization when eligible."""
        scale = self._resolve_qa_fused_scale()
        if scale is None:
            normed = self.q_a_layernorm(q)
            return (normed, normed) if return_norm_out else normed
        return self.q_a_layernorm(q, return_norm_out=return_norm_out)

    def forward_impl(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        attn_output: list[torch.Tensor],
        latent_cache_gen: Optional[torch.Tensor] = None,
        fused_a_output: Optional[torch.Tensor] = None,
    ) -> None:
        """Run the dense or sparse implementation of the shared MLA module.

        ``fused_a_output`` is an optional precomputed ``kv_a_proj_with_mqa(hidden_states)``
        (fused q_a/kv_a projection, one row per ``hidden_states`` row) for callers that
        compute it together with another projection of the same input; dense path only.
        """
        if self.sparse_attn_hooks is not None:
            if fused_a_output is not None:
                raise ValueError("fused_a_output is not supported with sparse attention hooks")
            self.sparse_attn_hooks.forward(
                self,
                position_ids,
                hidden_states,
                attn_metadata,
                attn_output,
            )
            return

        self._forward_impl(
            position_ids,
            hidden_states,
            attn_metadata,
            attn_output[0],
            latent_cache_gen=latent_cache_gen,
            fused_a_output=fused_a_output,
        )

    def _forward_impl(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        latent_cache_gen: Optional[torch.Tensor] = None,
        fused_a_output: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Forward pass for the MLA module. Writes result into output tensor in-place.

        Args:
            position_ids (Optional[torch.IntTensor]): The position IDs.
            hidden_states (torch.Tensor): The hidden states.
            attn_metadata (AttentionMetadata): The attention metadata.
            output (torch.Tensor): The output tensor to write results into.
            latent_cache_gen (Optional[torch.Tensor]): The latent cache used in generation.
            fused_a_output (Optional[torch.Tensor]): Precomputed
                ``kv_a_proj_with_mqa(hidden_states)`` (requires ``fuse_qkv_a_proj``),
                with at least ``num_tokens`` rows.
        """
        if fused_a_output is not None and (self.is_lite or not self.fuse_qkv_a_proj):
            raise ValueError("fused_a_output requires the fused q_a/kv_a projection")
        # split q, k, v into context and gen batches
        num_contexts = attn_metadata.num_contexts
        num_generations = attn_metadata.num_generations
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        num_tokens = attn_metadata.num_tokens

        hidden_states = _slice_hidden_states_to_num_tokens(hidden_states, num_tokens)
        if position_ids is not None:
            position_ids = position_ids[..., :num_tokens]

        if self.is_lite:
            compressed_kv, k_pe = self.kv_a_proj_with_mqa(hidden_states).split(
                [self.kv_lora_rank, self.qk_rope_head_dim], -1
            )
            compressed_kv = self.kv_a_layernorm(compressed_kv)
            q = hidden_states
        else:
            if self.fuse_qkv_a_proj:
                fused_a = (
                    self.kv_a_proj_with_mqa(hidden_states)
                    if fused_a_output is None
                    else fused_a_output[:num_tokens]
                )
                q, compressed_kv, k_pe = fused_a.split(
                    [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], -1
                )
            else:
                q = self.q_a_proj(hidden_states)
                compressed_kv, k_pe = self.kv_a_proj_with_mqa(hidden_states).split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], -1
                )

            q, compressed_kv = maybe_execute_in_parallel(
                lambda: self._q_a_layernorm_maybe_fused(q),
                lambda: self.kv_a_layernorm(compressed_kv),
                self.ln_events[0],
                self.ln_events[1],
                self.aux_stream,
            )

        q, latent_cache = maybe_execute_in_parallel(
            lambda: self.q_b_proj(q),
            lambda: torch.concat([compressed_kv, k_pe], dim=-1),
            self.ln_events[0],
            self.ln_events[1],
            self.aux_stream,
        )

        assert q.shape[0] == num_tokens, (
            f"Expect q.shape[0] to be {num_tokens}, but got {q.shape[0]}"
        )

        assert output is not None, "output must be provided"

        if num_contexts > 0:
            q_ctx = q[:num_ctx_tokens, ...]
            compressed_kv_ctx = compressed_kv[:num_ctx_tokens, ...]
            k_pe_ctx = k_pe[:num_ctx_tokens, ...]
            latent_cache_ctx = latent_cache[:num_ctx_tokens, ...]
            if self.apply_rotary_emb:
                assert position_ids is not None
                # position_ids spans [ctx..., gen...] in mixed batches; slice to
                # match q_ctx/k_pe_ctx so external RoPE uses ctx positions.
                ctx_position_ids = position_ids[..., :num_ctx_tokens]
                k_pe_ctx = self.apply_rope(q_ctx, k_pe_ctx, ctx_position_ids)
                # External RoPE is only used by backends that do not handle
                # fused RoPE internally, so keep latent_cache in sync.
                latent_cache_ctx = torch.cat([compressed_kv_ctx, k_pe_ctx], dim=-1)

            if self.llama_4_scaling:
                q_ctx = self._attention_scaling(q_ctx, position_ids[..., :num_ctx_tokens])

            self.forward_context(
                q_ctx,
                compressed_kv_ctx,
                k_pe_ctx,
                position_ids,
                attn_metadata,
                output[:num_ctx_tokens, :],
                latent_cache_ctx,
            )

        if num_generations > 0:
            q_gen = q[num_ctx_tokens:, ...]
            compressed_kv_gen = compressed_kv[num_ctx_tokens:, ...]
            k_pe_gen = k_pe[num_ctx_tokens:, ...]
            if latent_cache_gen is None:
                latent_cache_gen = latent_cache[num_ctx_tokens:, ...]

            if self.llama_4_scaling:
                q_gen = self._attention_scaling(q_gen, position_ids[..., num_ctx_tokens:])

            self.forward_absorption_generation(
                q_gen,
                compressed_kv_gen,
                k_pe_gen,
                attn_metadata,
                output[num_ctx_tokens:num_tokens, :],
                position_ids=position_ids,
                latent_cache=latent_cache_gen,
            )

    def _use_kvbproj_strided_out(self) -> bool:
        """Whether context KV expansion can write directly into strided outputs.

        This requires an SM100-family GPU and an unquantized BF16 kv_b_proj
        without bias. Other configurations retain the wide-GEMM path.
        """
        if not is_sm_100f():
            return False
        w = getattr(self.kv_b_proj, "weight", None)
        expected_shape = (
            self.num_heads_tp * (self.qk_nope_head_dim + self.v_head_dim),
            self.kv_lora_rank,
        )
        expected_numel = math.prod(expected_shape)
        return (
            w is not None
            and w.dtype == torch.bfloat16
            and tuple(w.shape) == expected_shape
            and w.numel() == expected_numel
            and getattr(self.kv_b_proj, "bias", None) is None
        )

    def _get_kvbproj_head_weights(self):
        """Return cached per-head [H, N, K] views of kv_b_proj.weight."""
        cached = getattr(self, "_kvbproj_head_weights_cache", None)
        weight = self.kv_b_proj.weight
        if cached is not None and cached[0] is weight:
            return cached[1], cached[2]

        nope_rows = self.num_heads_tp * self.qk_nope_head_dim
        weight_k = weight[:nope_rows].view(
            self.num_heads_tp,
            self.qk_nope_head_dim,
            self.kv_lora_rank,
        )
        weight_v = weight[nope_rows:].view(
            self.num_heads_tp,
            self.v_head_dim,
            self.kv_lora_rank,
        )
        self._kvbproj_head_weights_cache = (weight, weight_k, weight_v)
        return weight_k, weight_v

    def forward_context_default(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        latent_cache: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Dense MHA context path: expand KV via kv_b_proj and run attention."""
        k = torch.empty_like(q).view(-1, self.num_heads_tp, self.qk_head_dim)
        if self._use_kvbproj_strided_out():
            num_tokens = compressed_kv.shape[0]
            weight_k, weight_v = self._get_kvbproj_head_weights()
            compressed_kv_batched = compressed_kv.unsqueeze(0).expand(
                self.num_heads_tp,
                num_tokens,
                self.kv_lora_rank,
            )

            k_nope_out = k[..., : self.qk_nope_head_dim].transpose(0, 1)
            nope_cols = self.num_heads_tp * self.qk_nope_head_dim
            v_cols = self.num_heads_tp * self.v_head_dim
            kv_buffer = torch.empty(
                num_tokens,
                nope_cols + v_cols,
                dtype=q.dtype,
                device=q.device,
            )
            v = kv_buffer[:, nope_cols:]
            v_out = v.unflatten(
                -1,
                (self.num_heads_tp, self.v_head_dim),
            ).transpose(0, 1)

            torch.ops.trtllm.bmm_out(
                compressed_kv_batched,
                weight_k.transpose(1, 2),
                k_nope_out,
            )
            torch.ops.trtllm.bmm_out(
                compressed_kv_batched,
                weight_v.transpose(1, 2),
                v_out,
            )
        else:
            kv = self.kv_b_proj(compressed_kv)
            k_nope, v = kv.split(
                [
                    self.num_heads_tp * self.qk_nope_head_dim,
                    self.num_heads_tp * self.v_head_dim,
                ],
                -1,
            )
            maybe_compiled_copy_(
                k[..., : self.qk_nope_head_dim],
                k_nope.view(-1, self.num_heads_tp, self.qk_nope_head_dim),
            )
        # When rope_fusion=True (apply_rotary_emb=False), the rope portion
        # of k is left uninitialized here; the fused attention kernel
        # handles k_pe RoPE via latent_cache instead.
        if self.apply_rotary_emb:
            k[..., self.qk_nope_head_dim :] = k_pe.view(-1, 1, self.qk_rope_head_dim)
        k = k.view(-1, self.num_heads_tp * self.qk_head_dim)

        attn_output = self.mha.forward(
            q,
            k,
            v,
            attn_metadata,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                latent_cache=latent_cache,
                out_scale=self.out_scale,
                output=output,
            ),
        )

        return attn_output

    def forward_context_with_cached_kv(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        assert latent_cache is not None
        trtllm_attention = cast(TrtllmAttention, self.mha)

        # apply RoPE, append compressed_kv + k_pe to paged kv cache and assign q_pe to q
        trtllm_attention.mla_rope_append_paged_kv_assign_q(q, latent_cache, attn_metadata)

        # copy full_compressed_kv and full_k_pe from paged kv cache
        full_compressed_kv, full_k_pe = trtllm_attention.load_paged_kv_cache_for_mla(
            attn_metadata, q.dtype
        )
        assert (
            full_compressed_kv.shape[0]
            == attn_metadata.num_ctx_cached_tokens + attn_metadata.num_ctx_tokens
        )
        assert full_compressed_kv.shape[1] == self.kv_lora_rank
        assert (
            full_k_pe.shape[0] == attn_metadata.num_ctx_cached_tokens + attn_metadata.num_ctx_tokens
        )
        assert full_k_pe.shape[1] == self.qk_rope_head_dim
        assert full_compressed_kv.is_contiguous()
        assert full_k_pe.is_contiguous()

        # compute full_k_nope and full_v from full_compressed_kv
        full_kv = self.kv_b_proj(full_compressed_kv)
        full_k_nope, full_v = full_kv.split(
            [
                self.num_heads_tp * self.qk_nope_head_dim,
                self.num_heads_tp * self.v_head_dim,
            ],
            -1,
        )

        full_k_nope = full_k_nope.view(-1, self.num_heads_tp, self.qk_nope_head_dim)
        full_k_pe = full_k_pe.view(-1, 1, self.qk_rope_head_dim)
        full_k = mla_context_k(full_k_nope, full_k_pe)
        full_k = full_k.view(-1, self.num_heads_tp * self.qk_head_dim)

        # release pytorch activation memory
        full_compressed_kv = None
        full_k_pe = None
        full_kv = None
        full_k_nope = None

        # latent_cache must be None to differentiate from normal context phase,
        # so that we can skip applying RoPE and appending KV cache inside attention op
        attn_output = self.mha.forward(
            q,
            full_k,
            full_v,
            attn_metadata,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                latent_cache=None,
                out_scale=self.out_scale,
                output=output,
            ),
        )

        return attn_output

    def _fp8_kv_split_k_context_capable(
        self,
        trtllm_attention: TrtllmAttention,
        q: torch.Tensor,
        output: torch.Tensor,
    ) -> bool:
        """Whether this layer can run FP8-KV chunked prefill on the Rubin K3 split-K FMHA.

        The default FP8 path builds per-head K (K-nope concatenated with broadcast
        K-pe) and a BF16-to-FP8 copy of Q/K/V for the whole cached prefix; the
        split-K kernel reads K-pe once per token and the FP8 K/V come straight out of
        the kv_b_proj GEMM. The answer depends only on the layer and cache
        configuration, so it is computed once.
        """
        capable = getattr(self, "_fp8_kv_split_k_capable", None)
        if capable is None:
            capable = (
                _K3_SPLIT_K_CONTEXT_ENABLED
                and trtllm_attention.has_fp8_kv_cache
                and q.dtype == torch.bfloat16
                and output.dtype == torch.bfloat16
                and self.out_scale is None
                and trtllm_attention.supports_k3_fp8_split_k_context()
            )
            self._fp8_kv_split_k_capable = capable
        return capable

    def _compute_k3_ctx_fp4_flags(
        self,
        trtllm_attention: TrtllmAttention,
        q: torch.Tensor,
        output: torch.Tensor,
    ) -> tuple[bool, bool]:
        """``(use_fused_split_k_merge, use_fp8_kv_b)`` of the FP8 / FP4 latent-KV chunked prefill."""
        use_fused_split_k_merge = (
            q.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and self.out_scale is None
            and trtllm_attention.supports_k3_fp8_split_k_context()
        )

        use_fp8_kv_b = (
            use_fused_split_k_merge
            and get_sm_version() == 107
            and IS_CUTLASS_DSL_RUBIN_AVAILABLE
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
            and getattr(self.kv_b_proj, "bias", None) is None
            and (
                getattr(self.kv_b_proj, "supports_prequantized_input", False)
                or (
                    getattr(self.kv_b_proj, "quant_config", None) is not None
                    and self.kv_b_proj.quant_config.quant_mode.has_fp8_block_scales()
                    and (
                        getattr(self.kv_b_proj, "use_cute_dsl_blockscaling_mm", False)
                        or getattr(self.kv_b_proj, "disable_deep_gemm", False)
                    )
                )
            )
            and getattr(self.kv_b_proj, "weight", None) is not None
            and self.kv_b_proj.weight.dtype == torch.float8_e4m3fn
            and getattr(self.kv_b_proj, "weight_scale", None) is not None
            and self.kv_b_proj.weight_scale.dtype == torch.uint8
        )
        return use_fused_split_k_merge, use_fp8_kv_b

    def _k3_ctx_fp4_flags(
        self,
        trtllm_attention: TrtllmAttention,
        q: torch.Tensor,
        output: torch.Tensor,
    ) -> tuple[bool, bool]:
        """``_compute_k3_ctx_fp4_flags``, evaluated once per layer when the host trim is on.

        The flags read the Q / output dtypes, ``out_scale``, the kernel and device capability
        (fixed after construction) and the ``kv_b_proj`` weight, its scale and their dtypes. The
        memo is keyed on all of those, the module and weight objects by identity (the memo keeps
        them alive), so any change recomputes.
        """
        if not _host_trim.MLA_STATIC:
            return self._compute_k3_ctx_fp4_flags(trtllm_attention, q, output)
        proj = self.kv_b_proj
        weight = getattr(proj, "weight", None)
        scale = getattr(proj, "weight_scale", None)
        dtypes = (
            q.dtype,
            output.dtype,
            None if weight is None else weight.dtype,
            None if scale is None else scale.dtype,
            self.out_scale is None,
        )
        memo = self.__dict__.get("_k3_ctx_fp4_memo")
        if (
            memo is not None
            and memo[0] is proj
            and memo[1] is weight
            and memo[2] is scale
            and memo[3] == dtypes
        ):
            return memo[4]
        flags = self._compute_k3_ctx_fp4_flags(trtllm_attention, q, output)
        self._k3_ctx_fp4_memo = (proj, weight, scale, dtypes, flags)
        return flags

    def forward_context_with_chunked_prefill_fp4(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        latent_cache: torch.Tensor,
        attn_metadata: TrtllmAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Run FP4 or FP8 MLA chunked prefill through FP8 context partitions.

        NVFP4 latent caches always come here. FP8 latent caches come here when the
        Rubin K3 split-K context FMHA can serve the layer and the batch attends enough
        KV tokens (see ``_fp8_kv_split_k_context_capable`` and
        ``_k3_split_k_context_worthwhile``); this avoids materializing per-head K and
        a BF16-to-FP8 copy of the expanded prefix.
        """
        trtllm_attention = cast(TrtllmAttention, self.mha)
        if latent_cache is None:
            raise RuntimeError("FP4 MLA chunked prefill requires latent_cache.")
        fp4_kv_cache = trtllm_attention.uses_fp4_mla_attention
        use_fused_split_k_merge, use_fp8_kv_b = self._k3_ctx_fp4_flags(trtllm_attention, q, output)

        if not fp4_kv_cache and not use_fused_split_k_merge:
            raise RuntimeError("FP8-KV chunked prefill here requires the K3 split-K context FMHA.")

        # Fuse Q/K RoPE with cache append, then consume the rotated current K
        # directly from latent_cache.
        if fp4_kv_cache:
            trtllm_attention.append_fp4_mla_context_cache(q, latent_cache, attn_metadata)
        else:
            trtllm_attention.mla_rope_append_paged_kv_assign_q(q, latent_cache, attn_metadata)
        current_k_pe = latent_cache.reshape(
            -1,
            self.kv_lora_rank + self.qk_rope_head_dim,
        )[:, self.kv_lora_rank :]
        q_for_fmha = q
        fp8_unit_scale = None
        context_cu_q_seqlens = None
        if use_fused_split_k_merge:
            # The split-K kernel takes no Q/K/V scales, so its FP8 scratch must be
            # unit-scaled. NVFP4 MLA keeps a unit kv_cache_scaling_factor; an FP8
            # cache may carry a checkpoint scale, so use an explicit unit scale.
            fp8_unit_scale = (
                trtllm_attention.kv_cache_scaling_factor
                if fp4_kv_cache
                else _fp8_unit_scale(q.device)
            )
            q_for_fmha, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                q, fp8_unit_scale
            )
            context_cu_q_seqlens = attn_metadata.mla_prepare_ctx_cu_seqlens()
            if context_cu_q_seqlens is None:
                raise RuntimeError("K3 split-K context FMHA requires context requests.")

        self.softmax_stats_tensor = torch.empty(
            (attn_metadata.num_ctx_tokens, self.num_heads_tp, 2),
            dtype=torch.float,
            device=q.device,
        )
        attn_output = output
        if use_fused_split_k_merge:
            self.temp_softmax_stats_tensor = None
            temp_attn_output = None
        else:
            self.temp_softmax_stats_tensor = torch.empty_like(self.softmax_stats_tensor)
            temp_attn_output = q.new_empty(
                (q.size(0), self.num_heads_tp * self.v_head_dim),
            )

        def expand_kv(
            partition_compressed_kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            partition_k_pe: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_fp8_kv_b:
                if isinstance(partition_compressed_kv, tuple):
                    activation, activation_scale = partition_compressed_kv
                else:
                    activation, activation_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
                        partition_compressed_kv
                    )
                # NVFP4 MLA uses a fixed unit scale for the FP8 FMHA scratch.
                # Keep the BF16 intermediate rounding inside the GEMM epilogue.
                partition_kv = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                    activation,
                    self.kv_b_proj.weight,
                    activation_scale,
                    self.kv_b_proj.weight_scale,
                    output_dtype=torch.float8_e4m3fn,
                )
            else:
                partition_kv = self.kv_b_proj(partition_compressed_kv)
            if use_fused_split_k_merge:
                if fp8_unit_scale is None:
                    raise RuntimeError("K3 split-K context FMHA requires an FP8 scale.")
                if not use_fp8_kv_b:
                    partition_kv, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                        partition_kv, fp8_unit_scale
                    )
                if partition_k_pe.dtype != torch.float8_e4m3fn:
                    partition_k_pe, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                        partition_k_pe.contiguous(), fp8_unit_scale
                    )
            partition_k_nope, partition_v = partition_kv.split(
                [
                    self.num_heads_tp * self.qk_nope_head_dim,
                    self.num_heads_tp * self.v_head_dim,
                ],
                -1,
            )
            partition_k_nope = partition_k_nope.view(
                -1,
                self.num_heads_tp,
                self.qk_nope_head_dim,
            )
            partition_k_pe = partition_k_pe.view(-1, 1, self.qk_rope_head_dim)
            if use_fused_split_k_merge:
                return (
                    partition_k_nope.view(
                        -1,
                        self.num_heads_tp * self.qk_nope_head_dim,
                    ),
                    partition_k_pe,
                    partition_v,
                )
            partition_k = mla_context_k(partition_k_nope, partition_k_pe)
            return (
                partition_k.view(-1, self.num_heads_tp * self.qk_head_dim),
                partition_k_pe,
                partition_v,
            )

        def run_partition(
            partition_k: torch.Tensor,
            partition_k_pe: torch.Tensor,
            partition_v: torch.Tensor,
            attention_mask: PredefinedAttentionMask,
            kv_lens_cuda: torch.Tensor,
            kv_lens_cpu: torch.Tensor,
            max_kv_len: int,
            cu_kv_seqlens: Optional[torch.Tensor],
            merge_op: torch.Tensor,
        ) -> None:
            if use_fused_split_k_merge:
                if context_cu_q_seqlens is None or cu_kv_seqlens is None:
                    raise RuntimeError("K3 split-K context FMHA requires cumulative lengths.")
                trtllm_attention.forward_k3_fp8_split_k_context_partition(
                    q_for_fmha,
                    partition_k,
                    partition_k_pe,
                    partition_v,
                    attn_output,
                    self.softmax_stats_tensor,
                    merge_op,
                    context_cu_q_seqlens,
                    cu_kv_seqlens,
                    max_q_len=attn_metadata.max_ctx_seq_len,
                    max_kv_len=max_kv_len,
                    is_causal=attention_mask == PredefinedAttentionMask.CAUSAL,
                )
                return
            if self.temp_softmax_stats_tensor is None or temp_attn_output is None:
                raise RuntimeError("FP8 MLA context partition buffers are unavailable.")
            trtllm_attention.forward_fp4_mla_context_partition(
                q,
                partition_k,
                partition_v,
                attn_metadata,
                AttentionForwardArgs(
                    attention_input_type=AttentionInputType.context_only,
                    latent_cache=None,
                    out_scale=self.out_scale,
                    attention_mask=attention_mask,
                    softmax_stats_tensor=self.temp_softmax_stats_tensor,
                    chunked_prefill_buffer_batch_size=(
                        attn_metadata.runtime_features.chunked_prefill_buffer_batch_size
                    ),
                    output=temp_attn_output,
                ),
                kv_lens_cuda=kv_lens_cuda,
                kv_lens_cpu=kv_lens_cpu,
            )
            trtllm_attention.merge_attention_for_mla(
                attn_output,
                temp_attn_output,
                self.softmax_stats_tensor,
                self.temp_softmax_stats_tensor,
                merge_op,
                attn_metadata,
            )

        for loop_idx in range(attn_metadata.chunked_loop_num):
            cu_chunked_seq_len = attn_metadata.cu_chunked_seq_len[loop_idx]
            total_chunked_tokens = int(
                attn_metadata.host_cu_chunked_seq_len[
                    loop_idx,
                    attn_metadata.num_contexts,
                ]
            )
            chunked_compressed_kv, chunked_k_pe = trtllm_attention.load_chunked_kv_cache_for_mla(
                metadata=attn_metadata,
                num_ctx_cached_tokens=total_chunked_tokens,
                cu_chunked_seq_len=cu_chunked_seq_len,
                chunked_global_offset=attn_metadata.chunked_global_offset[loop_idx],
                chunked_max_seq_len=int(attn_metadata.max_chunk_len_per_loop[loop_idx]),
                out_dtype=q.dtype,
                output_format="mxfp8" if use_fp8_kv_b and fp4_kv_cache else "dense",
            )
            chunked_k, chunked_k_pe, chunked_v = expand_kv(
                chunked_compressed_kv,
                chunked_k_pe,
            )
            run_partition(
                chunked_k,
                chunked_k_pe,
                chunked_v,
                PredefinedAttentionMask.FULL,
                attn_metadata.chunked_seq_len[loop_idx],
                attn_metadata.host_chunked_seq_len[loop_idx],
                attn_metadata.max_chunk_len_per_loop[loop_idx],
                cu_chunked_seq_len if use_fused_split_k_merge else None,
                attn_metadata.merge_op_tensor[loop_idx],
            )

        current_k, current_k_pe, current_v = expand_kv(compressed_kv, current_k_pe)
        run_partition(
            current_k,
            current_k_pe,
            current_v,
            PredefinedAttentionMask.CAUSAL,
            attn_metadata.prompt_lens_cuda_runtime,
            attn_metadata.prompt_lens_cpu_runtime,
            attn_metadata.max_ctx_seq_len,
            context_cu_q_seqlens,
            attn_metadata.merge_op_tensor[attn_metadata.chunked_loop_num],
        )
        return attn_output

    def _fp8_kv_split_k_context_sm100_capable(
        self,
        trtllm_attention: TrtllmAttention,
        q: torch.Tensor,
        output: torch.Tensor,
    ) -> bool:
        """Whether FP8-KV chunked prefill on this layer can run on the SM100/SM103 split-K MLA context FMHA.

        Opt-in via ``TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT_SM100=1``. Decided once per layer: it depends only on the
        layer and the cache configuration.
        """
        capable = getattr(self, "_fp8_kv_split_k_sm100_capable", None)
        if capable is None:
            capable = False
            # Default off: the CuTe DSL runner is not even imported unless the gate is set.
            if _K3_SPLIT_K_CONTEXT_ENABLED and _K3_SPLIT_K_CONTEXT_SM100_ENABLED:
                from ..attention_backend.fmha import mla_context_splitk as splitk

                reason = splitk.unavailable_reason(trtllm_attention)
                if reason is None and (
                    q.dtype != torch.bfloat16
                    or output.dtype != torch.bfloat16
                    or self.out_scale is not None
                    or self.num_heads_tp != trtllm_attention.num_heads
                ):
                    reason = "requires BF16 Q/output without output quantization"
                if reason is None:
                    capable = True
                else:
                    logger.warning_once(
                        "TRTLLM_K3_FP8KV_SPLIT_K_CONTEXT_SM100=1 but the split-K MLA context FMHA is "
                        f"unavailable: {reason}; using the generic FP8 path.",
                        key=("k3_split_k_context_sm100_unavailable", reason),
                    )
            self._fp8_kv_split_k_sm100_capable = capable
        return capable

    def forward_context_with_chunked_prefill_splitk(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        latent_cache: torch.Tensor,
        attn_metadata: TrtllmAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """FP8-KV chunked prefill on the SM100/SM103 split-K MLA context FMHA.

        Same partitioning as ``forward_context_with_chunked_prefill`` (one partition per cached-KV loop, then the
        new tokens), but each partition is one kernel launch that reads ``k_nope``/``v`` straight from the
        FP8-quantized ``kv_b_proj`` output and ``k_pe`` once per token, and merges itself into ``output``. No per-head
        K concat, no BF16-to-FP8 copy of Q/K/V per partition and no separate merge kernel.
        """
        from ..attention_backend.fmha import mla_context_splitk as splitk

        trtllm_attention = cast(TrtllmAttention, self.mha)
        # apply RoPE, append compressed_kv + k_pe to the paged KV cache and assign q_pe to q (as the generic path)
        trtllm_attention.mla_rope_append_paged_kv_assign_q(q, latent_cache, attn_metadata)
        logger.info_once(
            "SM100 split-K FP8 MLA context FMHA engaged: split K (k_nope | k_pe) operand and "
            f"epilogue merge, heads/rank={self.num_heads_tp}",
            key="k3_split_k_context_sm100_engaged",
        )

        num_tokens = q.shape[0]
        num_heads = self.num_heads_tp
        unit_scale = _fp8_unit_scale(q.device)
        # Unit-scaled FP8 scratch (the cache's scale is checked to be 1 by the capability test).
        q_fp8, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(q, unit_scale)
        q_fp8 = q_fp8.view(num_tokens, num_heads, self.qk_head_dim)
        out3 = output.view(num_tokens, num_heads, self.v_head_dim)
        stats = torch.empty((num_tokens, num_heads, 2), dtype=torch.float32, device=q.device)
        cu_q = attn_metadata.mla_prepare_ctx_cu_seqlens()
        if cu_q is None:
            raise RuntimeError("split-K MLA context FMHA requires context requests.")
        # The cumulative cached lengths are int64 in the metadata; the kernel takes int32. One conversion per
        # iteration, shared by every layer.
        cached = getattr(attn_metadata, "_split_k_sm100_cu_chunked32", None)
        if cached is None or cached[0] is not attn_metadata.cu_chunked_seq_len:
            cached = (
                attn_metadata.cu_chunked_seq_len,
                attn_metadata.cu_chunked_seq_len.to(torch.int32),
            )
            attn_metadata._split_k_sm100_cu_chunked32 = cached
        cu_chunked32 = cached[1]
        sm_scale = self.softmax_scale
        max_q_len = int(attn_metadata.max_ctx_seq_len)

        def run_partition(partition_kv, partition_k_pe, cu_kv, max_kv, merge_op, causal):
            kv = self.kv_b_proj(partition_kv)
            kv_fp8, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(kv, unit_scale)
            k_pe_fp8, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                partition_k_pe, unit_scale
            )
            rows = kv_fp8.shape[0]
            split = num_heads * self.qk_nope_head_dim
            splitk.run_partition(
                q_fp8,
                kv_fp8[:, :split].view(rows, num_heads, self.qk_nope_head_dim),
                k_pe_fp8,
                kv_fp8[:, split:].view(rows, num_heads, self.v_head_dim),
                out3,
                stats,
                cu_q,
                cu_kv,
                merge_op,
                max_q=max_q_len,
                max_kv=max_kv,
                causal=causal,
                sm_scale=sm_scale,
            )

        for loop_idx in range(attn_metadata.chunked_loop_num):
            total_chunked_tokens = int(
                attn_metadata.host_cu_chunked_seq_len[loop_idx, attn_metadata.num_contexts]
            )
            chunked_compressed_kv, chunked_k_pe = trtllm_attention.load_chunked_kv_cache_for_mla(
                metadata=attn_metadata,
                num_ctx_cached_tokens=total_chunked_tokens,
                cu_chunked_seq_len=attn_metadata.cu_chunked_seq_len[loop_idx],
                chunked_global_offset=attn_metadata.chunked_global_offset[loop_idx],
                chunked_max_seq_len=int(attn_metadata.max_chunk_len_per_loop[loop_idx]),
                out_dtype=q.dtype,
            )
            run_partition(
                chunked_compressed_kv,
                chunked_k_pe,
                cu_chunked32[loop_idx],
                int(attn_metadata.max_chunk_len_per_loop[loop_idx]),
                attn_metadata.merge_op_tensor[loop_idx],
                False,
            )

        # the uncached (new) tokens: causal, rotated k_pe straight from the latent cache
        current_k_pe = latent_cache.reshape(-1, self.kv_lora_rank + self.qk_rope_head_dim)[
            :, self.kv_lora_rank :
        ].contiguous()
        run_partition(
            compressed_kv,
            current_k_pe,
            cu_q,
            max_q_len,
            attn_metadata.merge_op_tensor[attn_metadata.chunked_loop_num],
            True,
        )
        return output

    def forward_context_with_chunked_prefill(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        latent_cache: torch.Tensor,  # compressed_kv + k_pe [context_tokens, 1, lora_size + rope_size]
        attn_metadata: TrtllmAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        trtllm_attention = cast(TrtllmAttention, self.mha)
        # apply RoPE, append compressed_kv + k_pe to paged kv cache and assign q_pe to q
        trtllm_attention.mla_rope_append_paged_kv_assign_q(q, latent_cache, attn_metadata)

        # determine the number of loop
        # currently we assume that the chunk size is the same as the max_num_tokens
        chunked_loop_num = attn_metadata.chunked_loop_num

        # [total_token_q, num_heads, 2] -> [total_token_q, num_heads] float2
        self.softmax_stats_tensor = torch.empty(
            (attn_metadata.num_ctx_tokens, self.num_heads_tp, 2),
            dtype=torch.float,
            device="cuda",
        )
        self.temp_softmax_stats_tensor = torch.empty(
            (attn_metadata.num_ctx_tokens, self.num_heads_tp, 2),
            dtype=torch.float,
            device="cuda",
        )

        attn_output = output
        temp_attn_output = q.new_empty(
            (q.size(0), self.num_heads_tp * self.v_head_dim), dtype=q.dtype
        )

        # use fake cached_cu_seq_len for chunked loop
        origin_kv_lens_cuda_runtime = attn_metadata.kv_lens_cuda_runtime
        origin_kv_lens_runtime = attn_metadata.kv_lens_runtime
        origin_ctx_total_kv_len = attn_metadata.host_total_kv_lens[0]

        for loop_idx in range(chunked_loop_num):
            # {b, chunked_unit_size, h, kv_lora_rank + qk_rope_head_dim} zero padded
            # fetch `loop_idx` chunk from kv cache
            temp_cu_chunked_seq_len = attn_metadata.cu_chunked_seq_len[loop_idx]
            total_ctx_chunked_tokens = attn_metadata.host_cu_chunked_seq_len[
                loop_idx, attn_metadata.num_contexts
            ]
            chunked_global_offset = attn_metadata.chunked_global_offset[loop_idx]
            chunked_max_seq_len = attn_metadata.max_chunk_len_per_loop[loop_idx]
            chunked_compressed_kv, chunked_k_pe = trtllm_attention.load_chunked_kv_cache_for_mla(
                metadata=attn_metadata,
                num_ctx_cached_tokens=total_ctx_chunked_tokens,
                cu_chunked_seq_len=temp_cu_chunked_seq_len,
                chunked_global_offset=chunked_global_offset,
                chunked_max_seq_len=chunked_max_seq_len,
                out_dtype=q.dtype,
            )

            # up proj to uncompressed kv
            # [tokens, 2, h, kv_dim], without rope_dim
            chunked_kv = self.kv_b_proj(chunked_compressed_kv)
            chunked_k_nope, chunked_v = chunked_kv.split(
                [
                    self.num_heads_tp * self.qk_nope_head_dim,
                    self.num_heads_tp * self.v_head_dim,
                ],
                -1,
            )

            chunked_k_nope = chunked_k_nope.view(-1, self.num_heads_tp, self.qk_nope_head_dim)
            chunked_k_pe = chunked_k_pe.view(-1, 1, self.qk_rope_head_dim)
            chunked_k = mla_context_k(chunked_k_nope, chunked_k_pe)
            chunked_k = chunked_k.view(-1, self.num_heads_tp * self.qk_head_dim)

            # release pytorch activation memory
            chunked_compressed_kv = None
            chunked_k_pe = None
            chunked_kv = None
            chunked_k_nope = None

            # copy chunked_seq_len to replace kv_lens_runtime
            attn_metadata.kv_lens_runtime = attn_metadata.host_chunked_seq_len[loop_idx]
            attn_metadata.kv_lens_cuda_runtime = attn_metadata.chunked_seq_len[loop_idx]
            attn_metadata.host_total_kv_lens[0] = total_ctx_chunked_tokens

            # do not apply mask for attention within loop
            # latent_cache must be None to differentiate from normal context phase,
            # so that we can skip applying RoPE and appending KV cache inside attention op
            temp_attn_output = self.mha.forward(
                q,
                chunked_k,
                chunked_v,
                attn_metadata,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.context_only,
                    latent_cache=None,
                    out_scale=self.out_scale,
                    attention_mask=PredefinedAttentionMask.FULL,
                    softmax_stats_tensor=self.temp_softmax_stats_tensor,
                    chunked_prefill_buffer_batch_size=attn_metadata.runtime_features.chunked_prefill_buffer_batch_size,
                    output=temp_attn_output,
                ),
            )
            # merge attn result
            temp_merge_op = attn_metadata.merge_op_tensor[loop_idx]
            trtllm_attention.merge_attention_for_mla(
                attn_output,
                temp_attn_output,
                self.softmax_stats_tensor,
                self.temp_softmax_stats_tensor,
                temp_merge_op,
                attn_metadata,
            )

        # deal with the uncached kv
        kv = self.kv_b_proj(compressed_kv)
        _, k_pe = latent_cache.view([-1, self.kv_lora_rank + self.qk_rope_head_dim]).split(
            [self.kv_lora_rank, self.qk_rope_head_dim], -1
        )
        # final round of attention

        k_nope, v = kv.split(
            [
                self.num_heads_tp * self.qk_nope_head_dim,
                self.num_heads_tp * self.v_head_dim,
            ],
            -1,
        )

        k_nope = k_nope.view(-1, self.num_heads_tp, self.qk_nope_head_dim)
        k_pe = k_pe.view(-1, 1, self.qk_rope_head_dim)
        k = mla_context_k(k_nope, k_pe)
        k = k.view(-1, self.num_heads_tp * self.qk_head_dim)

        # copy q_lens to replace kv_lens_runtime
        attn_metadata.kv_lens_runtime = attn_metadata.prompt_lens_cpu_runtime
        attn_metadata.kv_lens_cuda_runtime = attn_metadata.prompt_lens_cuda_runtime
        attn_metadata.host_total_kv_lens[0] = (
            attn_metadata.prompt_lens_cpu_runtime[: attn_metadata.num_contexts].sum().item()
        )

        # latent_cache must be None to differentiate from normal context phase,
        # so that we can skip applying RoPE and appending KV cache inside attention op
        temp_attn_output = self.mha.forward(
            q,
            k,
            v,
            attn_metadata,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                latent_cache=None,
                out_scale=self.out_scale,
                softmax_stats_tensor=self.temp_softmax_stats_tensor,
                chunked_prefill_buffer_batch_size=attn_metadata.runtime_features.chunked_prefill_buffer_batch_size,
                output=temp_attn_output,
            ),
        )
        temp_merge_op = attn_metadata.merge_op_tensor[chunked_loop_num]
        trtllm_attention.merge_attention_for_mla(
            attn_output,
            temp_attn_output,
            self.softmax_stats_tensor,
            self.temp_softmax_stats_tensor,
            temp_merge_op,
            attn_metadata,
        )
        # copy back kv_lens_runtime and kv_lens_cuda_runtime
        attn_metadata.kv_lens_runtime = origin_kv_lens_runtime
        attn_metadata.kv_lens_cuda_runtime = origin_kv_lens_cuda_runtime
        attn_metadata.host_total_kv_lens[0] = origin_ctx_total_kv_len

        return attn_output

    @staticmethod
    @functools.cache
    def cached_warmup_forward_context_with_cached_kv(
        num_heads_tp,
        qk_nope_head_dim,
        qk_rope_head_dim,
        kv_lora_rank,
        v_head_dim,
        dtype,
        device,
    ):
        """Compile the context-K kernel before the first prefill over cached KV.

        Both k_pe layouts are warmed: a contiguous chunk load and the rope
        slice of a latent-cache row. The kernel does not specialize on the
        token count, so one small call per layout covers every prefill size.
        """
        k_nope = torch.empty(
            2,
            num_heads_tp * (qk_nope_head_dim + v_head_dim),
            dtype=dtype,
            device=device,
        )[:, : num_heads_tp * qk_nope_head_dim].view(2, num_heads_tp, qk_nope_head_dim)
        chunked_k_pe = torch.empty(2, 1, qk_rope_head_dim, dtype=dtype, device=device)
        k_pe = torch.empty(2, 1, kv_lora_rank + qk_rope_head_dim, dtype=dtype, device=device)[
            :, :, -qk_rope_head_dim:
        ]
        mla_context_k(k_nope, chunked_k_pe)
        mla_context_k(k_nope, k_pe)

    def forward_context(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        latent_cache: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(attn_metadata, FlashInferAttentionMetadata):
            if (
                attn_metadata.enable_context_mla_with_cached_kv
                and attn_metadata.num_ctx_cached_tokens > 0
            ):
                return self.forward_absorption_context(
                    q,
                    compressed_kv,
                    k_pe,
                    attn_metadata,
                    output,
                    position_ids=position_ids,
                    latent_cache=latent_cache,
                )

        if isinstance(self.mha, TrtllmAttention):
            assert isinstance(attn_metadata, TrtllmAttentionMetadata)
            trtllm_attention = cast(TrtllmAttention, self.mha)
            # Compile the context-K kernel used by the chunked-prefill and
            # cached-kv paths before the first prefill that reuses cached KV,
            # so that prefill does not stall on the compile.
            # The warm-ups below are idempotent per (layer, dtype, device): once one has run, the
            # base path only re-evaluates its (memoized) conditions and calls a no-op.
            warm_key = (q.dtype, q.device) if _host_trim.MLA_STATIC else None
            if (
                warm_key is None or self.__dict__.get("_k3_ctx_warm_cached_kv") != warm_key
            ) and trtllm_attention.has_cached_kv_for_mla_context_warmup(attn_metadata):
                self.cached_warmup_forward_context_with_cached_kv(
                    self.num_heads_tp,
                    self.qk_nope_head_dim,
                    self.qk_rope_head_dim,
                    self.kv_lora_rank,
                    self.v_head_dim,
                    q.dtype,
                    q.device,
                )
                if warm_key is not None:
                    self._k3_ctx_warm_cached_kv = warm_key
            fp8_kv_split_k_capable = self._fp8_kv_split_k_context_capable(
                trtllm_attention, q, output
            )
            if warm_key is None or self.__dict__.get("_k3_ctx_warm_split_k") != warm_key:
                if fp8_kv_split_k_capable:
                    _warmup_k3_split_k_context_fmha(self.num_heads_tp, q.device.index)
                elif self._fp8_kv_split_k_context_sm100_capable(trtllm_attention, q, output):
                    # JIT-compile both kernel variants at the first context forward (the engine warmup batch), so no
                    # real request pays the compile.
                    from ..attention_backend.fmha import mla_context_splitk as splitk

                    splitk.warmup_once(q.device, self.num_heads_tp)
                if warm_key is not None:
                    self._k3_ctx_warm_split_k = warm_key
            if (
                trtllm_attention.is_chunked_prefill_for_mla_context(attn_metadata)
                and get_sm_version() >= 100
            ):
                if not trtllm_attention.uses_fp4_mla_attention and mla_ctx_absorb.eligible(
                    self, attn_metadata, q, latent_cache
                ):
                    if mla_ctx_absorb.CHECK > mla_ctx_absorb._state["checked"]:
                        mla_ctx_absorb._state["checked"] += 1
                        return mla_ctx_absorb.checked_forward(
                            self,
                            q,
                            latent_cache,
                            attn_metadata,
                            output,
                            lambda q_, lc_, md_, out_: self.forward_context_with_chunked_prefill(
                                q_, compressed_kv, lc_, md_, out_
                            ),
                        )
                    return mla_ctx_absorb.forward_absorbed_context(
                        self, q, latent_cache, attn_metadata, output
                    )
                if trtllm_attention.uses_fp4_mla_attention or (
                    fp8_kv_split_k_capable and _k3_split_k_context_worthwhile(attn_metadata)
                ):
                    return self.forward_context_with_chunked_prefill_fp4(
                        q,
                        compressed_kv,
                        latent_cache,
                        attn_metadata,
                        output,
                    )
                if (
                    self._fp8_kv_split_k_context_sm100_capable(trtllm_attention, q, output)
                    and q.is_contiguous()
                    and output.is_contiguous()
                    and (attn_metadata.num_ctx_cached_tokens + attn_metadata.num_ctx_tokens)
                    >= _K3_SPLIT_K_CONTEXT_SM100_MIN_KV_TOKENS
                ):
                    return self.forward_context_with_chunked_prefill_splitk(
                        q, compressed_kv, latent_cache, attn_metadata, output
                    )
                return self.forward_context_with_chunked_prefill(
                    q, compressed_kv, latent_cache, attn_metadata, output
                )
            elif trtllm_attention.has_cached_kv_for_mla_context(
                attn_metadata
            ) or trtllm_attention.is_chunked_prefill_for_mla_context(attn_metadata):
                return self.forward_context_with_cached_kv(q, latent_cache, attn_metadata, output)
        return self.forward_context_default(
            q, compressed_kv, k_pe, position_ids, attn_metadata, output, latent_cache
        )

    def _helix_v_up_enabled(self) -> bool:
        """Whether Helix generation projects V before the CP all-to-all."""
        return (
            self.mapping.has_cp_helix() and getattr(self, "helix_v_b_proj_full", None) is not None
        )

    def _helix_project_v_partials(self, partial_o: torch.Tensor) -> torch.Tensor:
        """Apply every head's V up-projection to this CP rank's partial outputs.

        The CP combine is a per-head weighted sum of the ranks' partial outputs,
        so it commutes with the per-head linear V projection. Projecting first
        shrinks each head's all-to-all payload from ``kv_lora_rank`` to
        ``v_head_dim`` values. ``helix_v_b_proj_full`` is the BF16
        ``[num_heads_tp, v_head_dim, kv_lora_rank]`` weight of all heads.
        """
        num_tokens = partial_o.shape[0]
        partial_v = partial_o.new_empty((num_tokens, self.num_heads_tp, self.v_head_dim))
        torch.ops.trtllm.bmm_out(
            partial_o.view(num_tokens, self.num_heads_tp, self.kv_lora_rank).transpose(0, 1),
            self.helix_v_b_proj_full.transpose(1, 2),
            partial_v.transpose(0, 1),
        )
        return partial_v.view(num_tokens, self.num_heads_tp * self.v_head_dim)

    def _bmm_bf16_out(
        self,
        a: torch.Tensor,
        b_no_transpose: torch.Tensor,
        b_transposed: torch.Tensor,
        output: torch.Tensor,
        ugpu_weight_shards: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        """BMM with optional CuTe DSL bf16 acceleration on Blackwell/Rubin."""
        if not self.use_cute_dsl_bf16_bmm:
            torch.ops.trtllm.bmm_out(a, b_transposed, output)
            return

        sm_version = get_sm_version()
        if sm_version == 107 and ugpu_weight_shards is not None:
            weight_0, weight_1 = ugpu_weight_shards
            torch.ops.trtllm.cute_dsl_bf16_bmm_ugpu_inplace_rubin(a, weight_0, weight_1, output)
        elif is_sm_100f(sm_version):
            bf16_bmm_op = (
                torch.ops.trtllm.cute_dsl_bf16_bmm_rubin
                if sm_version == 107
                else torch.ops.trtllm.cute_dsl_bf16_bmm_blackwell
            )
            bf16_bmm_op(a, b_no_transpose, output)
        else:
            torch.ops.trtllm.bmm_out(a, b_transposed, output)

    def _has_full_absorption_weights(self) -> bool:
        if getattr(self, "kv_lora_rank", None) != 512 or getattr(self, "v_head_dim", None) != 128:
            return False
        # The Rubin BF16 BMM requires its K dimension to be 16-byte aligned.
        # qk_nope_head_dim is K for the absorbed K projection.
        if getattr(self, "qk_nope_head_dim", 0) % 8 != 0:
            return False

        k_weight = getattr(self, "k_b_proj_trans", None)
        v_weight = getattr(self, "v_b_proj", None)
        if not isinstance(k_weight, torch.Tensor) or not isinstance(v_weight, torch.Tensor):
            return False
        if k_weight.is_meta or v_weight.is_meta:
            return False

        expected_k_shape = (
            self.num_heads_tp,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
        )
        expected_v_shape = (
            self.num_heads_tp_cp,
            self.v_head_dim,
            self.kv_lora_rank,
        )
        return (
            k_weight.dtype == v_weight.dtype
            and tuple(k_weight.shape) == expected_k_shape
            and tuple(v_weight.shape) == expected_v_shape
            and k_weight.numel() == math.prod(expected_k_shape)
            and v_weight.numel() == math.prod(expected_v_shape)
        )

    def _copy_absorption_weight_shards(
        self, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._ugpu_runtime is not None
        num_partitions = self._ugpu_runtime.num_partitions
        assert weight.shape[1] % num_partitions == 0

        shard_n = weight.shape[1] // num_partitions
        shards = []
        for partition_id in range(num_partitions):
            weight_slice = weight[
                :,
                partition_id * shard_n : (partition_id + 1) * shard_n,
                :,
            ]
            with self._ugpu_runtime.partition_weight_context(partition_id):
                shard = torch.empty_like(
                    weight_slice,
                    memory_format=torch.contiguous_format,
                )
                shard.copy_(weight_slice)
            shards.append(shard)
        assert len(shards) == 2
        return shards[0], shards[1]

    def _rebuild_ugpu_bf16_bmm_weight_shards(self) -> None:
        """Rebuild localized BF16 absorption weights from the full parameters."""
        self._ugpu_k_b_proj_trans_shards = None
        self._ugpu_v_b_proj_shards = None

        if getattr(self, "is_deepseek_v4", False) or not self._has_full_absorption_weights():
            return

        ugpu_policy = getattr(self, "_ugpu_policy", None)
        if ugpu_policy is None:
            return
        plan = UgpuExecutionPlanner(ugpu_policy).plan_bf16_bmm(
            dtype=self.k_b_proj_trans.dtype,
            use_cute_dsl_bf16_bmm=getattr(self, "use_cute_dsl_bf16_bmm", False),
        )
        if not plan.enabled:
            return

        if getattr(self, "_ugpu_runtime", None) is None:
            self._ugpu_runtime = UgpuRuntime(plan.num_partitions)

        k_shards = self._copy_absorption_weight_shards(self.k_b_proj_trans)
        v_shards = self._copy_absorption_weight_shards(self.v_b_proj)
        self._ugpu_runtime.prepare_for_capture(plan)
        self._ugpu_k_b_proj_trans_shards = k_shards
        self._ugpu_v_b_proj_shards = v_shards

    def forward_absorption_generation(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        latent_cache: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        q_nope, q_pe = q.view([-1, self.num_heads_tp, self.qk_head_dim]).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        # fused_q contains 1) the result of the following bmm with shape [num_tokens, num_heads, kv_lora_rank]
        # 2) rope(q_pe) with shape [num_tokens, num_heads, qk_rope_head_dim]. rope is applied inside AttentionOp
        num_seqs = attn_metadata.num_seqs

        cu_q_seqlens = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
        cu_kv_seqlens = torch.empty(num_seqs + 1, dtype=torch.int32, device=q.device)
        fmha_scheduler_counter = torch.empty(1, dtype=torch.uint32, device=q.device)
        use_fp8_mla = getattr(self.mqa, "has_fp8_kv_cache", False) or getattr(
            self.mqa, "has_fp4_kv_cache", False
        )

        mla_bmm1_scale = None
        mla_bmm2_scale = None
        quant_q_buffer = None
        if use_fp8_mla:
            mla_bmm1_scale = torch.empty(2, dtype=torch.float32, device=q.device)
            mla_bmm2_scale = torch.empty(1, dtype=torch.float32, device=q.device)
            quant_q_buffer = torch.empty(
                num_tokens,
                self.num_heads_tp,
                (self.kv_lora_rank + self.qk_rope_head_dim),
                dtype=torch.uint8,
                device=q.device,
            )

        if hasattr(self, "k_b_proj_trans"):
            fused_q = torch.empty(
                [
                    num_tokens,
                    self.num_heads_tp,
                    (self.kv_lora_rank + self.qk_rope_head_dim),
                ],
                dtype=q.dtype,
                device=q.device,
            )

            fp4_mla = isinstance(self.mqa, TrtllmAttention) and self.mqa.uses_fp4_mla_attention
            if fp4_mla and latent_cache is None:
                raise RuntimeError(
                    "FP4 MLA generation requires fused Q quantization, RoPE, "
                    "and cache update on the TRT-LLM backend, which needs a "
                    "latent cache to append into."
                )
            # The absorption weight dtype is deliberately not constrained here.
            # It follows kv_b_proj: an FP8 block-scaled checkpoint yields
            # float8_e4m3fn, anything else the module dtype. Both have a BMM
            # below that writes q_nope into the same fused_q slice, and an
            # unsupported dtype is rejected there. Requiring bfloat16 at this
            # point rejected every FP8-attention Kimi K3 checkpoint outright.
            fuse_fp4_q_quant = fp4_mla
            fp4_rope_kwargs = {"fuse_fp4_q_quant": True} if fuse_fp4_q_quant else {}

            def _mla_gen_rope():
                if self.apply_rotary_emb:
                    # Non-fused backends (Vanilla / FlashInfer) do not fuse RoPE
                    # in the attention kernel. Reuse apply_rope, which rotates
                    # q's q_pe slice in place, then copy rotated k_pe into the
                    # latent cache that the backend appends.
                    assert position_ids is not None
                    assert latent_cache is not None
                    gen_position_ids = position_ids[..., attn_metadata.num_ctx_tokens :]
                    k_pe_rope = self.apply_rope(q, k_pe, gen_position_ids)
                    fused_q[..., self.kv_lora_rank :] = q_pe
                    latent_cache[..., self.kv_lora_rank :] = k_pe_rope
                else:
                    # Fused backend (TRTLLM): RoPE, latent-cache append and the
                    # trtllm-gen scheduler buffers are all produced in-kernel.
                    self.mqa.mla_rope_generation(
                        fused_q,
                        q_pe,
                        latent_cache,
                        attn_metadata,
                        cu_q_seqlens,
                        cu_kv_seqlens,
                        fmha_scheduler_counter,
                        mla_bmm1_scale,
                        mla_bmm2_scale,
                        quant_q_buffer,
                        **fp4_rope_kwargs,
                    )

            rope_stream = self.aux_stream if not use_fp8_mla else None
            # BF16 absorption weight: the module weight, or the dequantized copy
            # that an FP8 block-scaled kv_b_proj keeps for the SM100-family BMM.
            w_kc_bf16 = (
                self.k_b_proj_trans
                if self.k_b_proj_trans.dtype == torch.bfloat16
                else self.k_b_proj_trans_dequant
            )
            if (
                self.fp8_nope_q_absorb
                and use_fp8_mla
                and not fp4_mla
                and latent_cache is not None
                and w_kc_bf16 is not None
                and w_kc_bf16.dtype == torch.bfloat16
                and (
                    self._fp8_q_unit_scale is not None
                    or not torch.cuda.is_current_stream_capturing()
                )
            ):
                # The FP8 query (absorbed q_nope, then q_pe) straight from one
                # kernel; the RoPE kernel, independent of it, only appends the
                # KV and fills the scheduler buffers and BMM scales. The unit
                # query scale is created on the first eager call (a capture
                # before it takes the BF16 path below).
                if self._fp8_q_unit_scale is None:
                    self._fp8_q_unit_scale = torch.ones(1, dtype=torch.float32, device=q.device)
                maybe_execute_in_parallel(
                    lambda: mla_fp8_q_absorb_nope(
                        q.view([-1, self.num_heads_tp, self.qk_head_dim]),
                        w_kc_bf16,
                        quant_q_buffer,
                        self.qk_nope_head_dim,
                        self.qk_rope_head_dim,
                    ),
                    lambda: self.mqa.mla_rope_generation(
                        fused_q,
                        q_pe,
                        latent_cache,
                        attn_metadata,
                        cu_q_seqlens,
                        cu_kv_seqlens,
                        fmha_scheduler_counter,
                        mla_bmm1_scale,
                        mla_bmm2_scale,
                        quant_q_buffer,
                        quant_scale_qkv=self._fp8_q_unit_scale,
                        q_rope_applied=True,
                    ),
                    self.ln_events[0],
                    self.ln_events[1],
                    self.aux_stream,
                )
            elif self.k_b_proj_trans.dtype == torch.bfloat16:
                # [num_heads, num_tokens, self.qk_nope_head_dim]
                q_nope_t = q_nope.transpose(0, 1)
                # [num_heads, num_tokens, self.kv_lora_rank]
                q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)

                # [num_heads, num_tokens, self.qk_nope_head_dim] x [num_heads, kv_lora_rank, qk_nope_head_dim]
                # -> [num_heads, num_tokens, kv_lora_rank] -> [num_tokens, num_heads, kv_lora_rank]
                # The output of bmm is written directly into fused_q
                maybe_execute_in_parallel(
                    lambda: self._bmm_bf16_out(
                        q_nope_t,
                        self.k_b_proj_trans,
                        self.k_b_proj_trans.transpose(1, 2),
                        q_nope_out,
                        self._ugpu_k_b_proj_trans_shards,
                    ),
                    _mla_gen_rope,
                    self.ln_events[0],
                    self.ln_events[1],
                    rope_stream,
                )

            elif self.k_b_proj_trans.dtype == torch.float8_e4m3fn:
                # [num_heads, num_tokens, self.kv_lora_rank]
                q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)

                maybe_execute_in_parallel(
                    lambda: fp8_block_scaling_bmm_out(
                        q_nope,
                        self.k_b_proj_trans,
                        self.k_b_proj_trans_scale,
                        q_nope_out,
                        self.k_b_proj_trans_dequant,
                        self.use_cute_dsl_blockscaling_bmm,
                    ),
                    _mla_gen_rope,
                    self.ln_events[0],
                    self.ln_events[1],
                    rope_stream,
                )
            else:
                raise NotImplementedError(
                    f"Missing bmm impl for dtype: {self.k_b_proj_trans.dtype}."
                )

            fused_q = fused_q.view(
                [
                    num_tokens,
                    self.num_heads_tp * (self.kv_lora_rank + self.qk_rope_head_dim),
                ]
            )
        else:
            raise RuntimeError("MLA absorption requires k_b_proj_trans")

        return self._attend_absorbed_generation(
            fused_q,
            attn_metadata,
            output,
            position_ids=position_ids,
            latent_cache=latent_cache,
            q_pe=q_pe,
            cu_q_seqlens=cu_q_seqlens,
            cu_kv_seqlens=cu_kv_seqlens,
            fmha_scheduler_counter=fmha_scheduler_counter,
            mla_bmm1_scale=mla_bmm1_scale,
            mla_bmm2_scale=mla_bmm2_scale,
            quant_q_buffer=quant_q_buffer,
            **kwargs,
        )

    def _attend_absorbed_generation(
        self,
        fused_q: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        *,
        position_ids: Optional[torch.Tensor],
        latent_cache: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        fmha_scheduler_counter: torch.Tensor,
        mla_bmm1_scale: Optional[torch.Tensor],
        mla_bmm2_scale: Optional[torch.Tensor],
        quant_q_buffer: Optional[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        """Generation attention on the absorbed query ``fused_q`` ``[tokens, heads * (kv_lora_rank +
        qk_rope_head_dim)]`` (or its FP8 twin ``quant_q_buffer``), then the V up-projection into
        ``output``."""
        num_tokens = fused_q.shape[0]
        helix_v_up = self._helix_v_up_enabled()
        attn_out_latent = self._attn_forward_gen(
            self.mqa,
            fused_q,
            None,
            None,
            position_ids,
            attn_metadata,
            helix_v_up=helix_v_up,
            attention_input_type=AttentionInputType.generation_only,
            out_scale=self.out_scale,
            latent_cache=latent_cache,  # kvcache and k_pe
            q_pe=q_pe,  # used by `invokeMLARopeGeneration`
            cu_q_seqlens=cu_q_seqlens,  # used by `mlaGeneration`
            cu_kv_seqlens=cu_kv_seqlens,  # used by `mlaGeneration`
            fmha_scheduler_counter=fmha_scheduler_counter,  # used by `mlaGeneration`
            mla_bmm1_scale=mla_bmm1_scale,  # used by `mlaGeneration`
            mla_bmm2_scale=mla_bmm2_scale,  # used by `mlaGeneration`
            quant_q_buffer=quant_q_buffer,  # used by `mlaGeneration`
            **kwargs,
        )
        fused_q = None

        if helix_v_up:
            # The V up-projection already ran before the all-to-all.
            assert attn_out_latent.shape == (num_tokens, self.num_heads_tp_cp * self.v_head_dim)
            output.view(attn_out_latent.shape).copy_(attn_out_latent)
            return output

        # note: if we do not have CP, then num_heads_tp_cp == num_heads_tp
        assert (
            attn_out_latent.shape[0] == num_tokens
            and attn_out_latent.shape[1] == self.num_heads_tp_cp * self.kv_lora_rank
        )

        # [seq, num_heads, kv_lora_rank]
        attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])

        attn_output = output.view([num_tokens, self.num_heads_tp_cp, self.v_head_dim])

        if self.v_b_proj.dtype == torch.bfloat16:
            # [num_heads, seq, kv_lora_rank] x [num_heads, kv_lora_rank, v_head_dim]
            # -> [num_heads, seq, v_head_dim]
            self._bmm_bf16_out(
                attn_out_latent.transpose(0, 1),
                self.v_b_proj,
                self.v_b_proj.transpose(1, 2),
                attn_output.transpose(0, 1),
                self._ugpu_v_b_proj_shards,
            )
        elif self.v_b_proj.dtype == torch.float8_e4m3fn:
            fp8_block_scaling_bmm_out(
                attn_out_latent,
                self.v_b_proj,
                self.v_b_proj_scale,
                attn_output.transpose(0, 1),
                self.v_b_proj_dequant,
                self.use_cute_dsl_blockscaling_bmm,
            )
        else:
            raise NotImplementedError(f"Missing bmm impl for dtype: {self.v_b_proj.dtype}.")

        return output

    def forward_absorption_context(
        self,
        q: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        latent_cache: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        q_rope_applied = kwargs.pop("q_rope_applied", False)

        q_nope, q_pe = q.view([-1, self.num_heads_tp, self.qk_head_dim]).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        if hasattr(self, "k_b_proj_trans"):
            # fused_q contains 1) the result of the following bmm with shape [num_tokens, num_heads, kv_lora_rank]
            # 2) rope(q_pe) with shape [num_tokens, num_heads, qk_rope_head_dim]. rope is applied inside AttentionOp
            fused_q = torch.empty(
                [
                    num_tokens,
                    self.num_heads_tp,
                    (self.kv_lora_rank + self.qk_rope_head_dim),
                ],
                dtype=q.dtype,
                device=q.device,
            )

            if self.k_b_proj_trans.dtype == torch.bfloat16:
                # [num_heads, num_tokens, self.qk_nope_head_dim]
                q_nope_t = q_nope.transpose(0, 1)
                # [num_heads, num_tokens, self.kv_lora_rank]
                q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)

                # [num_heads, num_tokens, self.qk_nope_head_dim] x [num_heads, kv_lora_rank, qk_nope_head_dim]
                # -> [num_heads, num_tokens, kv_lora_rank] -> [num_tokens, num_heads, kv_lora_rank]
                # The output of bmm is written directly into fused_q
                self._bmm_bf16_out(
                    q_nope_t,
                    self.k_b_proj_trans,
                    self.k_b_proj_trans.transpose(1, 2),
                    q_nope_out,
                    self._ugpu_k_b_proj_trans_shards,
                )
            elif self.k_b_proj_trans.dtype == torch.float8_e4m3fn:
                # [num_heads, num_tokens, self.kv_lora_rank]
                q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)

                fp8_block_scaling_bmm_out(
                    q_nope,
                    self.k_b_proj_trans,
                    self.k_b_proj_trans_scale,
                    q_nope_out,
                    self.k_b_proj_trans_dequant,
                    self.use_cute_dsl_blockscaling_bmm,
                )
            else:
                raise NotImplementedError(
                    f"Missing bmm impl for dtype: {self.k_b_proj_trans.dtype}."
                )

            if self.apply_rotary_emb or q_rope_applied:
                fused_q[..., self.kv_lora_rank :] = q_pe
            fused_q = fused_q.view(
                [
                    num_tokens,
                    self.num_heads_tp * (self.kv_lora_rank + self.qk_rope_head_dim),
                ]
            )
        else:
            raise RuntimeError("MLA absorption requires k_b_proj_trans")

        attn_out_latent = self._attn_forward_gen(
            self.mqa,
            fused_q,
            None,
            None,
            position_ids,
            attn_metadata,
            attention_input_type=AttentionInputType.context_only,
            out_scale=self.out_scale,
            latent_cache=latent_cache,  # kvcache and k_pe
            q_pe=q_pe,  # used by applyMLARopeAndAssignQKVKernelOptContext
            **kwargs,
        )
        fused_q = None

        # note: if we do not have CP, then num_heads_tp_cp == num_heads_tp
        assert (
            attn_out_latent.shape[0] == q.shape[0]
            and attn_out_latent.shape[1] == self.num_heads_tp_cp * self.kv_lora_rank
        )

        # [seq, num_heads, kv_lora_rank]
        attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])

        attn_output = output.view([num_tokens, self.num_heads_tp_cp, self.v_head_dim])

        if self.v_b_proj.dtype == torch.bfloat16:
            # [num_heads, seq, kv_lora_rank] x [num_heads, kv_lora_rank, v_head_dim]
            # -> [num_heads, seq, v_head_dim]
            self._bmm_bf16_out(
                attn_out_latent.transpose(0, 1),
                self.v_b_proj,
                self.v_b_proj.transpose(1, 2),
                attn_output.transpose(0, 1),
                self._ugpu_v_b_proj_shards,
            )
        elif self.v_b_proj.dtype == torch.float8_e4m3fn:
            fp8_block_scaling_bmm_out(
                attn_out_latent,
                self.v_b_proj,
                self.v_b_proj_scale,
                attn_output.transpose(0, 1),
                self.v_b_proj_dequant,
                self.use_cute_dsl_blockscaling_bmm,
            )
        else:
            raise NotImplementedError(f"Missing bmm impl for dtype: {self.v_b_proj.dtype}.")

        return output

    def _forward_custom_op(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_output: list[torch.Tensor],
        latent_cache_gen: Optional[torch.Tensor],
    ) -> None:
        """Run the dense or sparse registered custom-op implementation."""
        if self.sparse_attn_hooks is not None and self.sparse_attn_hooks.forward_custom_op(
            self,
            hidden_states,
            position_ids,
            attn_output,
            latent_cache_gen,
        ):
            return

        output = attn_output[0]
        if len(attn_output) != 1:
            raise RuntimeError("MLA custom ops require exactly one output tensor.")

        if isinstance(hidden_states, Fp4QuantizedTensor):
            maybe_bcg_mla_custom_op_inplace(
                hidden_states.unquantized_hidden_states,
                position_ids,
                self.layer_idx_str,
                output,
                latent_cache_gen,
                hidden_states.fp4_tensor,
                hidden_states.scaling_factor,
            )
        else:
            maybe_bcg_mla_custom_op_inplace(
                hidden_states,
                position_ids,
                self.layer_idx_str,
                output,
                latent_cache_gen,
            )

    def _project_output(
        self,
        attn_output: list[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        all_reduce_params: Optional[AllReduceParams],
    ) -> torch.Tensor:
        """Apply the MLA output projection."""
        if self.sparse_attn_hooks is not None:
            output = self.sparse_attn_hooks.project_output(
                self,
                attn_output,
                position_ids,
                attn_metadata,
                all_reduce_params,
            )
            if output is not None:
                return output

        return self._project_output_impl(
            attn_output[0], position_ids, attn_metadata, all_reduce_params
        )

    def _project_output_impl(
        self,
        attn_output: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        all_reduce_params: Optional[AllReduceParams],
    ) -> torch.Tensor:
        """Apply the default MLA output projection implementation."""
        return _helix_cp_output_projection(
            self.o_proj,
            attn_output,
            attn_metadata,
            all_reduce_params,
            self.mapping,
            self.mapping_o,
            self.layer_idx,
        )

    def forward(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        all_reduce_params: Optional[AllReduceParams] = None,
        latent_cache_gen: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = _helix_cp_allgather_input(
            hidden_states, attn_metadata, self.mapping, self.layer_idx
        )

        if self.register_to_config:
            output_hidden_states = hidden_states
            if isinstance(hidden_states, Fp4QuantizedTensor):
                assert hidden_states.unquantized_hidden_states is not None, (
                    "MLA.forward received an Fp4QuantizedTensor without a "
                    "unquantized_hidden_states view"
                )
                output_hidden_states = hidden_states.unquantized_hidden_states
            attn_output = [
                torch.ops.trtllm.create_mla_outputs(output_hidden_states, self.layer_idx_str)
            ]
            self._forward_custom_op(
                hidden_states,
                position_ids,
                attn_output,
                latent_cache_gen,
            )
        else:
            attn_output = self._create_outputs(hidden_states, attn_metadata)
            self.forward_impl(
                position_ids,
                hidden_states,
                attn_metadata,
                attn_output=attn_output,
                latent_cache_gen=latent_cache_gen,
            )

        return self._project_output(attn_output, position_ids, attn_metadata, all_reduce_params)

    def resmooth_parameters(self, module_weight, module_weight_scale, recipe=(1, 128, 128)):
        weight, weight_scale = fp8_utils.resmooth_to_fp8_e8m0(module_weight, module_weight_scale)

        transfromed_scale = fp8_utils.transform_sf_into_required_layout(
            weight_scale,
            mn=weight.shape[1],
            k=weight.shape[2],
            recipe=recipe,
            num_groups=weight.shape[0],
            is_sfa=False,
        )

        weight_param = torch.nn.Parameter(weight, requires_grad=False)
        scale_param = torch.nn.Parameter(transfromed_scale, requires_grad=False)

        return weight_param, scale_param

    def transform_weights(self) -> None:
        if self._weights_transformed:
            return
        sparse_attn_hooks = getattr(self, "sparse_attn_hooks", None)
        if sparse_attn_hooks is not None:
            sparse_attn_hooks.transform_weights(self)
        if sparse_attn_hooks is not None and not sparse_attn_hooks.need_absorption:
            self._weights_transformed = True
            return

        has_fp8_block_scales = bool(
            self.kv_b_proj.quant_config
            and self.kv_b_proj.quant_config.quant_mode.has_fp8_block_scales()
        )
        if get_sm_version() == 120 and has_fp8_block_scales:
            self.k_b_proj_trans, self.k_b_proj_trans_scale = self.resmooth_parameters(
                self.k_b_proj_trans, self.k_b_proj_trans_scale, recipe=(1, 128, 128)
            )

            self.v_b_proj, self.v_b_proj_scale = self.resmooth_parameters(
                self.v_b_proj, self.v_b_proj_scale, recipe=(1, 128, 128)
            )
        self._weights_transformed = True

    def cache_derived_state(self) -> None:
        self._kvbproj_head_weights_cache = None
        self._rebuild_ugpu_bf16_bmm_weight_shards()
        self._weights_transformed = True

    def post_load_weights(self) -> None:
        self.transform_weights()
        self.cache_derived_state()
