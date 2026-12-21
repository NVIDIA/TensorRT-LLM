# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import math
import random
import types
from dataclasses import dataclass
from typing import List
from unittest import mock

import pytest
import torch

import tensorrt_llm
from tensorrt_llm._torch.attention import mla as mla_module
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType, MLAParams, PositionalEmbeddingParams, RopeParams)
from tensorrt_llm._torch.attention.backends.trtllm import \
    TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import (LlmRequest,
                                                        LlmRequestState,
                                                        SamplingConfig)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import (get_sm_version, str_dtype_to_binding,
                                 torch_dtype_to_str)
from tensorrt_llm.functional import PositionEmbeddingType, RopeEmbeddingUtils
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.sampling_params import SamplingParams


# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def calculate_ref_result_ctx(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                             compressed_kv: torch.Tensor, k_pe: torch.Tensor,
                             rope_cos_sin: torch.Tensor, num_heads: int,
                             num_kv_heads: int, qk_nope_head_dim: int,
                             qk_rope_head_dim: int, v_head_dim: int,
                             sequence_lengths: List[int], q_scaling: float):
    """
    use standard attention to calculate the reference result by iterating over each request
    q shape: (total_tokens, num_heads * qk_head_dim)
    k shape: (total_tokens, num_kv_heads * qk_head_dim)
    v shape: (total_tokens, num_kv_heads * v_head_dim)
    compressed_kv shape: (total_tokens, kv_lora_rank)
    k_pe shape: (total_tokens, qk_rope_head_dim)
    rope_cos_sin shape: (max_position_embeddings, 2, qk_rope_head_dim)
    """
    num_requests = len(sequence_lengths)
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

    # Reshape inputs for reference calculation
    q_reshaped = []
    k_reshaped = []
    v_reshaped = []
    k_pe_ref_list = []
    total_tokens = 0
    for i in range(num_requests):
        q_seq = q[total_tokens:total_tokens + sequence_lengths[i]].unflatten(
            -1, [num_heads, qk_head_dim])
        k_seq = k[total_tokens:total_tokens + sequence_lengths[i]].unflatten(
            -1, [num_kv_heads, qk_head_dim])
        v_seq = v[total_tokens:total_tokens + sequence_lengths[i]].unflatten(
            -1, [num_kv_heads, v_head_dim])

        q_pe_seq = q_seq[..., -qk_rope_head_dim:]
        k_pe_seq = k_pe[total_tokens:total_tokens +
                        sequence_lengths[i]].unsqueeze(-2)
        cos, sin = rope_cos_sin[:sequence_lengths[i]].chunk(2, dim=-2)
        q_pe_seq = q_pe_seq.unflatten(-1, [-1, 2]).transpose(
            -2, -1).flatten(start_dim=-2)
        k_pe_seq = k_pe_seq.unflatten(-1, [-1, 2]).transpose(
            -2, -1).flatten(start_dim=-2)
        q_pe_seq = ((q_pe_seq * cos) +
                    (rotate_half(q_pe_seq) * sin)).to(dtype=q_seq.dtype)
        k_pe_seq = ((k_pe_seq * cos) +
                    (rotate_half(k_pe_seq) * sin)).to(dtype=k_seq.dtype)
        q_seq[..., -qk_rope_head_dim:] = q_pe_seq
        k_seq[..., -qk_rope_head_dim:] = k_pe_seq
        k_pe_ref_list.append(k_pe_seq)

        q_reshaped.append(q_seq.transpose(
            0, 1))  # (num_heads, seq_len, qk_head_dim)
        k_reshaped.append(k_seq.transpose(
            0, 1))  # (num_kv_heads, seq_len, qk_head_dim)
        v_reshaped.append(v_seq.transpose(
            0, 1))  # (num_kv_heads, seq_len, v_head_dim)

        total_tokens += sequence_lengths[i]

    # Calculate reference result batch by batch
    ref_results = []
    for i in range(num_requests):
        q = q_reshaped[i]  # (num_heads, seq_len, qk_head_dim)
        k = k_reshaped[i]  # (num_kv_heads, seq_len, qk_head_dim)
        v = v_reshaped[i]  # (num_kv_heads, seq_len, v_head_dim)

        # Handle grouped-query attention if num_heads > num_kv_heads
        if num_heads > num_kv_heads:
            assert num_heads % num_kv_heads == 0
            num_kv_groups = num_heads // num_kv_heads
            k = repeat_kv(k.unsqueeze(0), num_kv_groups).squeeze(0)
            v = repeat_kv(v.unsqueeze(0), num_kv_groups).squeeze(0)

        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(
            1, 2)) / (q_scaling * math.sqrt(qk_head_dim))

        # For causal mask, we block future tokens (upper triangular above the diagonal)
        seq_len = q.shape[1]
        causal_mask = torch.triu(torch.ones(seq_len,
                                            seq_len,
                                            device=q.device,
                                            dtype=torch.bool),
                                 diagonal=1)
        attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))

        # Apply softmax to get attention probabilities
        attn_weights = torch.nn.functional.softmax(attn_weights,
                                                   dim=-1,
                                                   dtype=torch.float32).to(
                                                       q.dtype)

        # Apply attention weights to values
        attn_output = torch.matmul(attn_weights,
                                   v)  # (num_heads, seq_len, v_head_dim)

        # Reshape back to (seq_len, num_heads*v_head_dim)
        attn_output = attn_output.transpose(0, 1).contiguous().view(
            sequence_lengths[i], num_heads * v_head_dim)
        ref_results.append(attn_output)

    ref_result = torch.cat(ref_results)
    k_pe_ref = torch.cat(k_pe_ref_list).squeeze(-2)
    latent_cache = torch.cat([compressed_kv, k_pe_ref], dim=-1)
    return ref_result, latent_cache


def calculate_ref_result_gen(fused_q: torch.Tensor, q_pe: torch.Tensor,
                             compressed_kv: torch.Tensor, k_pe: torch.Tensor,
                             latent_cache: torch.Tensor,
                             rope_cos_sin: torch.Tensor, num_heads: int,
                             kv_lora_rank: int, qk_nope_head_dim: int,
                             qk_rope_head_dim: int, sequence_lengths: List[int],
                             q_scaling: float):
    """
    use standard attention to calculate the reference result by iterating over each request
    fused_q shape: (num_tokens, num_heads * (kv_lora_rank + qk_rope_head_dim))
    q_pe shape: (num_tokens, num_heads, qk_rope_head_dim)
    compressed_kv shape: (num_requests, kv_lora_rank)
    k_pe shape: (num_requests, qk_rope_head_dim)
    latent_cache shape: (total_tokens, kv_lora_rank + qk_rope_head_dim)
    rope_cos_sin shape: (max_position_embeddings, 2, qk_rope_head_dim)
    """
    num_requests = len(sequence_lengths)
    seq_len_q = fused_q.shape[0] // num_requests

    # Reshape inputs for reference calculation
    q_reshaped = []
    k_reshaped = []
    v_reshaped = []
    latent_cache_list = []
    total_tokens = 0
    for i in range(num_requests):
        fused_q_seq = fused_q[i * seq_len_q:(i + 1) * seq_len_q].unflatten(
            -1, [num_heads, kv_lora_rank + qk_rope_head_dim])
        q_pe_seq = q_pe[i * seq_len_q:(i + 1) * seq_len_q]
        compressed_kv_seq = compressed_kv[i * seq_len_q:(i + 1) *
                                          seq_len_q].unsqueeze(-2)
        k_pe_seq = k_pe[i * seq_len_q:(i + 1) * seq_len_q].unsqueeze(-2)
        latent_cache_seq = latent_cache[total_tokens:total_tokens +
                                        sequence_lengths[i]].unsqueeze(-2)

        cos, sin = rope_cos_sin[sequence_lengths[i]:sequence_lengths[i] +
                                seq_len_q].chunk(2, dim=-2)
        q_pe_seq = q_pe_seq.unflatten(-1, [-1, 2]).transpose(
            -2, -1).flatten(start_dim=-2)
        k_pe_seq = k_pe_seq.unflatten(-1, [-1, 2]).transpose(
            -2, -1).flatten(start_dim=-2)
        q_pe_seq = ((q_pe_seq * cos) +
                    (rotate_half(q_pe_seq) * sin)).to(dtype=q_pe_seq.dtype)
        k_pe_seq = ((k_pe_seq * cos) +
                    (rotate_half(k_pe_seq) * sin)).to(dtype=k_pe_seq.dtype)
        fused_q_seq[..., -qk_rope_head_dim:] = q_pe_seq
        latent_cache_seq = torch.cat([
            latent_cache_seq,
            torch.cat([compressed_kv_seq, k_pe_seq], dim=-1)
        ],
                                     dim=0)
        latent_cache_list.append(latent_cache_seq)

        q_reshaped.append(fused_q_seq.transpose(
            0, 1))  # (num_heads, seq_len_q, kv_lora_rank + qk_rope_head_dim)
        k_reshaped.append(latent_cache_seq.transpose(
            0, 1))  # (1, seq_len_kv, kv_lora_rank + qk_rope_head_dim)
        v_reshaped.append(latent_cache_seq[..., :kv_lora_rank].transpose(
            0, 1))  # (1, seq_len_kv, kv_lora_rank)

        total_tokens += sequence_lengths[i]

    # Calculate reference result batch by batch
    ref_results = []
    for i in range(num_requests):
        q = q_reshaped[
            i]  # (num_heads, seq_len_q, kv_lora_rank + qk_rope_head_dim)
        k = k_reshaped[i]  # (1, seq_len_kv, kv_lora_rank + qk_rope_head_dim)
        v = v_reshaped[i]  # (1, seq_len_kv, kv_lora_rank)

        # Handle grouped-query attention
        k = repeat_kv(k.unsqueeze(0), num_heads).squeeze(0)
        v = repeat_kv(v.unsqueeze(0), num_heads).squeeze(0)

        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(1, 2)) / (
            q_scaling * math.sqrt(qk_nope_head_dim + qk_rope_head_dim))

        # Use MTP mask by default if seqlen_q > 1.
        seq_len_q = q.shape[1]
        seq_len_kv = k.shape[1]
        mask = torch.zeros(seq_len_q,
                           seq_len_kv,
                           device=q.device,
                           dtype=torch.bool)
        for qi in range(seq_len_q):
            for ki in range(seq_len_kv - seq_len_q + 1 + qi, seq_len_kv):
                mask[qi, ki] = 1
        attn_weights = attn_weights.masked_fill(mask, float('-inf'))
        # Apply softmax to get attention probabilities
        attn_weights = torch.nn.functional.softmax(attn_weights,
                                                   dim=-1,
                                                   dtype=torch.float32).to(
                                                       q.dtype)

        # Apply attention weights to values
        attn_output = torch.matmul(attn_weights,
                                   v)  # (num_heads, 1, kv_lora_rank)

        # Reshape back to (seq_len_q, num_heads*kv_lora_rank)
        attn_output = attn_output.transpose(0, 1).contiguous().view(
            -1, num_heads * kv_lora_rank)
        ref_results.append(attn_output)

    ref_result = torch.cat(ref_results)
    latent_cache = torch.cat(latent_cache_list).squeeze(-2)
    return ref_result, latent_cache


@dataclass(kw_only=True, frozen=True)
class Scenario:
    dtype: torch.dtype = torch.bfloat16
    kv_cache_dtype: torch.dtype = torch.bfloat16
    num_layers: int = 1
    num_heads: int = 128
    num_kv_heads: int = 128
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    hidden_size: int = 7168
    max_position_embeddings: int = 163840
    rope_theta: float = 10000.0
    rope_beta_fast: int = 32
    rope_beta_slow: int = 1
    rope_factor: float = 40.0
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    rope_original_max_position_embeddings: int = 4096
    rope_type: str = "yarn"
    model_type: str = "deepseek_v3"
    kv_cache_tokens_per_block: int = 32


@dataclass(kw_only=True, frozen=True)
class RopeConfig:
    hidden_size: int = 7168
    num_attention_heads: int = 128
    rope_scaling: dict = {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 40.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "type": "yarn",
    },
    max_position_embeddings: int = 163840
    rope_theta: float = 10000.0
    qk_rope_head_dim: int = 64
    model_type: str = "deepseek_v3"


def apply_mla_rope(tensor: torch.Tensor, positions: list,
                   rope_cos_sin: torch.Tensor) -> torch.Tensor:
    """Apply MLA-style RoPE to the last dimension of tensor.

    Reorders from interleaved to pair format (unflatten/transpose/flatten),
    then applies standard (cos, sin) rotation. Used to pre-apply RoPE for
    backends that do not fuse RoPE internally (e.g. FlashInfer MLA).

    Args:
        tensor: [..., qk_rope_head_dim]
        positions: list of integer position indices, length = tensor.shape[0]
        rope_cos_sin: [max_pos, 2, qk_rope_head_dim]

    Returns:
        tensor with RoPE applied (same shape/dtype)
    """
    pos = torch.tensor(positions, dtype=torch.long)
    cos_sin = rope_cos_sin[pos]  # [num_tokens, 2, qk_rope_head_dim]
    cos = cos_sin[:, 0]  # [num_tokens, qk_rope_head_dim]
    sin = cos_sin[:, 1]  # [num_tokens, qk_rope_head_dim]
    # Expand to match tensor dimensions
    for _ in range(tensor.dim() - 2):
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    # Reorder: interleaved -> pair format
    t = tensor.unflatten(-1, [-1, 2]).transpose(-2, -1).flatten(start_dim=-2)
    rotated = (t * cos + rotate_half(t) * sin).to(tensor.dtype)
    return rotated


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :,
                                  None, :, :].expand(batch, num_key_value_heads,
                                                     n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen,
                                 head_dim)


# Set seed for reproducibility.
random.seed(0)
min_context_sequence_length = 1
max_context_sequence_length = 1000
min_num_contexts = 1
max_num_contexts = 64
random_context_sequence_lengths = [
    random.randint(min_context_sequence_length, max_context_sequence_length)
    for _ in range(random.randint(min_num_contexts, max_num_contexts))
]

# Define test data
context_sequence_lengths = [
    [10, 12, 5],
    [100, 300, 20, 10],
    [253, 253, 253, 253],
    [100, 1110, 1000, 1000],
    [10] * 64,
    random_context_sequence_lengths,
]
# Use MTP by default if seqlen_q > 1.
generation_seq_len_q = [1, 4]
num_generation_steps = [10]

# tokens_per_block = 32 for blackwell
cuda_capability = torch.cuda.get_device_capability() if torch.cuda.device_count(
) > 0 else (0, 0)
tokens_per_block = 32 if cuda_capability >= (10, 0) else 64

kv_cache_dtype_list = [torch.bfloat16]
if cuda_capability in [(8, 9), (9, 0), (10, 0), (12, 0)]:
    kv_cache_dtype_list.append(torch.float8_e4m3fn)
scenarios = [
    Scenario(kv_cache_dtype=kv_cache_dtype,
             num_layers=num_layers,
             kv_cache_tokens_per_block=tokens_per_block)
    for kv_cache_dtype in kv_cache_dtype_list for num_layers in [1, 2]
]

accuracy_dict = {
    torch.bfloat16: (3e-2, 3e-3),
    torch.float8_e4m3fn: (4e-1, 4e-2),
}


@pytest.mark.parametrize(
    "sm_version,expected_path",
    [
        (90, "cached_kv"),
        (99, "cached_kv"),
        (100, "chunked_prefill"),
    ],
)
@pytest.mark.cpu_only
def test_mla_chunked_prefill_dispatch_by_sm(sm_version, expected_path,
                                            monkeypatch):
    import tensorrt_llm._torch.attention.mla as mla_module

    class FakeTrtllmAttention:
        uses_fp4_mla_attention = False

        @staticmethod
        def has_cached_kv_for_mla_context_warmup(_metadata):
            return False

        @staticmethod
        def is_chunked_prefill_for_mla_context(_metadata):
            return True

        @staticmethod
        def has_cached_kv_for_mla_context(_metadata):
            return False

    class FakeMetadata:
        helix_context_local_slots = None

    class FakeAttention:

        def __init__(self):
            self.mha = FakeTrtllmAttention()

        @staticmethod
        def forward_context_with_chunked_prefill(*_args, **_kwargs):
            return "chunked_prefill"

        @staticmethod
        def forward_context_with_cached_kv(*_args, **_kwargs):
            return "cached_kv"

        @staticmethod
        def forward_context_default(*_args, **_kwargs):
            return "default"

    monkeypatch.setattr(mla_module, "TrtllmAttention", FakeTrtllmAttention)
    monkeypatch.setattr(mla_module, "TrtllmAttentionMetadata", FakeMetadata)
    monkeypatch.setattr(mla_module, "get_sm_version", lambda: sm_version)

    q = torch.empty((1, 8), dtype=torch.float16)
    compressed_kv = torch.empty((1, 4), dtype=torch.float16)
    k_pe = torch.empty((1, 4), dtype=torch.float16)
    position_ids = torch.zeros((1, ), dtype=torch.int64)
    output = torch.empty((1, 8), dtype=torch.float16)
    latent_cache = torch.empty((1, 1, 8), dtype=torch.float16)

    result = mla_module.MLA.forward_context(
        FakeAttention(),
        q,
        compressed_kv,
        k_pe,
        position_ids,
        FakeMetadata(),
        output,
        latent_cache,
    )
    assert result == expected_path


@pytest.mark.parametrize("fp4_cache", [False, True],
                         ids=["non-fp4-kv", "fp4-kv"])
@pytest.mark.parametrize("owned_prefill", [False, True],
                         ids=["ordinary-prefill", "owner-only-prefill"])
@pytest.mark.cpu_only
def test_mla_owned_prefill_rejects_fp4_before_cache_update(
        fp4_cache: bool, owned_prefill: bool,
        monkeypatch: pytest.MonkeyPatch) -> None:
    backend = mock.Mock(spec=mla_module.TrtllmAttention)
    backend.uses_fp4_mla_attention = fp4_cache
    metadata = mock.Mock(spec=TrtllmAttentionMetadata)
    metadata.helix_context_local_slots = object() if owned_prefill else None
    attention = types.SimpleNamespace(
        mha=backend,
        num_context_heads=2,
        qk_head_dim=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=2,
        kv_lora_rank=4,
        apply_rotary_emb=True,
        out_scale=None,
        _use_kvbproj_strided_out=lambda: False,
        _project_context_kv=mock.Mock(return_value=torch.zeros((3, 8))),
    )
    q = torch.zeros((3, 8))
    compressed_kv = torch.zeros((3, 4))
    k_pe = torch.zeros((3, 2))
    position_ids = torch.arange(3)
    output = torch.empty((3, 4))
    latent_cache = torch.zeros((3, 6))
    backend.forward.return_value = output
    monkeypatch.setattr(mla_module, "maybe_compiled_copy_",
                        lambda dst, src: dst.copy_(src))

    def forward() -> torch.Tensor:
        return mla_module.MLA.forward_context_default(attention, q,
                                                      compressed_kv, k_pe,
                                                      position_ids, metadata,
                                                      output, latent_cache)

    if fp4_cache and owned_prefill:
        with pytest.raises(NotImplementedError,
                           match="Owner-only Helix prefill.*FP4"):
            forward()
        backend.mla_rope_append_paged_kv_assign_q.assert_not_called()
        attention._project_context_kv.assert_not_called()
        backend.forward.assert_not_called()
    else:
        assert forward() is output
        attention._project_context_kv.assert_called_once_with(compressed_kv)
        backend.forward.assert_called_once()
        if owned_prefill:
            backend.mla_rope_append_paged_kv_assign_q.assert_called_once_with(
                q, latent_cache, metadata)
        else:
            backend.mla_rope_append_paged_kv_assign_q.assert_not_called()
        forward_args = backend.forward.call_args.kwargs["forward_args"]
        expected_latent_cache = None if owned_prefill else latent_cache
        assert forward_args.latent_cache is expected_latent_cache


@pytest.mark.cpu_only
@pytest.mark.parametrize("cached_tokens", [0, 64], ids=["fresh", "cached"])
def test_mla_helix_fp4_rejected_before_context_dispatch(cached_tokens) -> None:
    backend = mock.Mock(spec=mla_module.TrtllmAttention)
    backend.uses_fp4_mla_attention = True
    metadata = mock.Mock(spec=TrtllmAttentionMetadata)
    metadata.helix_context_local_slots = object()
    metadata.num_ctx_cached_tokens = cached_tokens
    attention = types.SimpleNamespace(mha=backend)

    with pytest.raises(NotImplementedError,
                       match="Owner-only Helix prefill.*FP4"):
        mla_module.MLA.forward_context(attention, None, None, None, None,
                                       metadata, None)
    backend.has_cached_kv_for_mla_context_warmup.assert_not_called()
    backend.is_chunked_prefill_for_mla_context.assert_not_called()
    backend.append_fp4_mla_context_cache.assert_not_called()


# Pre-merge cells cover both KV cache managers, both KV cache dtypes, single
# and multi-layer caches, standard and MTP decode (q=1, 4), and short/long/
# large-batch/random prompt shapes while marking the remaining cross-product
# post_merge.
def _is_mla_pre_merge_cell(params: dict) -> bool:
    sc = params["scenario"]
    lens = params["context_sequence_lengths"]
    q_len = params["generation_seq_len_q"]
    v2 = params["v2_kv_cache"]
    is_bf16 = sc.kv_cache_dtype == torch.bfloat16
    if is_bf16 and sc.num_layers == 1 and q_len == 1 and lens == [10, 12, 5]:
        return True
    if is_bf16 and sc.num_layers == 2 and q_len == 4 and lens == [
            100, 300, 20, 10
    ]:
        return True
    if is_bf16 and sc.num_layers == 1 and q_len == 1 and v2 and lens == [10
                                                                         ] * 64:
        return True
    if is_bf16 and sc.num_layers == 1 and q_len == 4 and v2 and lens == [
            253, 253, 253, 253
    ]:
        return True
    if is_bf16 and sc.num_layers == 2 and q_len == 1 and not v2 and lens == [
            100, 1110, 1000, 1000
    ]:
        return True
    if is_bf16 and sc.num_layers == 1 and q_len == 1 and v2 and lens == random_context_sequence_lengths:
        return True
    if not is_bf16 and sc.num_layers == 1 and q_len == 1 and lens == [
            10, 12, 5
    ]:
        return True
    if not is_bf16 and sc.num_layers == 2 and q_len == 4 and v2 and lens == [
            100, 1110, 1000, 1000
    ]:
        return True
    if not is_bf16 and sc.num_layers == 1 and q_len == 4 and not v2 and lens == [
            100, 300, 20, 10
    ]:
        return True
    if not is_bf16 and sc.num_layers == 2 and q_len == 1 and v2 and lens == random_context_sequence_lengths:
        return True
    return False


PRE_MERGE_CELLS = {
    "test_attention_mla": _is_mla_pre_merge_cell,
}


# Convert parameterized tests to pytest parametrize
@pytest.mark.parametrize("scenario", scenarios, ids=lambda x: f"scenario: {x}")
@pytest.mark.parametrize("context_sequence_lengths",
                         context_sequence_lengths,
                         ids=lambda x: f"context_sequence_lengths: {x}")
@pytest.mark.parametrize("generation_seq_len_q",
                         generation_seq_len_q,
                         ids=lambda x: f"generation_seq_len_q: {x}")
@pytest.mark.parametrize("num_generation_steps",
                         num_generation_steps,
                         ids=lambda x: f"num_generation_steps: {x}")
@pytest.mark.parametrize("v2_kv_cache", [True, False],
                         ids=["v2_kv_cache", "v1_kv_cache"])
def test_attention_mla(scenario: Scenario, context_sequence_lengths: List[int],
                       generation_seq_len_q: int,
                       num_generation_steps: List[int], v2_kv_cache: bool):
    """Test MLA computation for both context and generation phases"""

    num_heads = scenario.num_heads
    num_kv_heads = scenario.num_kv_heads
    q_lora_rank = scenario.q_lora_rank
    kv_lora_rank = scenario.kv_lora_rank
    qk_nope_head_dim = scenario.qk_nope_head_dim
    qk_rope_head_dim = scenario.qk_rope_head_dim
    v_head_dim = scenario.v_head_dim
    rope_config = RopeConfig(
        hidden_size=scenario.hidden_size,
        num_attention_heads=scenario.num_heads,
        rope_scaling={
            "beta_fast": scenario.rope_beta_fast,
            "beta_slow": scenario.rope_beta_slow,
            "factor": scenario.rope_factor,
            "mscale": scenario.rope_mscale,
            "mscale_all_dim": scenario.rope_mscale_all_dim,
            "original_max_position_embeddings":
            scenario.rope_original_max_position_embeddings,
            "type": scenario.rope_type,
        },
        max_position_embeddings=scenario.max_position_embeddings,
        rope_theta=scenario.rope_theta,
        qk_rope_head_dim=scenario.qk_rope_head_dim,
        model_type=scenario.model_type,
    )
    kv_cache_tokens_per_block = scenario.kv_cache_tokens_per_block
    num_layers = scenario.num_layers
    device = torch.device('cuda')
    dtype = scenario.dtype
    kv_cache_dtype = scenario.kv_cache_dtype

    print(
        f"--------------------------------Test for scenario: {scenario} start--------------------------------"
    )

    _run_test_for_backend("TRTLLM", num_heads, num_kv_heads, num_layers,
                          q_lora_rank, kv_lora_rank, qk_nope_head_dim,
                          qk_rope_head_dim, v_head_dim, rope_config,
                          kv_cache_tokens_per_block, device, dtype,
                          kv_cache_dtype, context_sequence_lengths,
                          generation_seq_len_q, num_generation_steps,
                          v2_kv_cache)


@pytest.mark.parametrize(
    "kv_cache_dtype,skip_correction_threshold",
    [(torch.bfloat16, 32.0), (torch.float8_e4m3fn, 8.0)],
    ids=["bf16_kv_cache", "fp8_kv_cache"],
)
def test_attention_mla_skip_correction(kv_cache_dtype: torch.dtype,
                                       skip_correction_threshold: float):
    """Test MLA skip-correction with production shapes and both KV dtypes."""
    if not torch.cuda.is_available() or get_sm_version() not in (100, 103):
        pytest.skip("MLA skip-correction is supported only on SM100 and SM103")

    scenario = Scenario(kv_cache_dtype=kv_cache_dtype,
                        num_layers=1,
                        kv_cache_tokens_per_block=32)
    rope_config = RopeConfig(
        hidden_size=scenario.hidden_size,
        num_attention_heads=scenario.num_heads,
        rope_scaling={
            "beta_fast": scenario.rope_beta_fast,
            "beta_slow": scenario.rope_beta_slow,
            "factor": scenario.rope_factor,
            "mscale": scenario.rope_mscale,
            "mscale_all_dim": scenario.rope_mscale_all_dim,
            "original_max_position_embeddings":
            scenario.rope_original_max_position_embeddings,
            "type": scenario.rope_type,
        },
        max_position_embeddings=scenario.max_position_embeddings,
        rope_theta=scenario.rope_theta,
        qk_rope_head_dim=scenario.qk_rope_head_dim,
        model_type=scenario.model_type,
    )
    _run_test_for_backend(
        "TRTLLM",
        scenario.num_heads,
        scenario.num_kv_heads,
        scenario.num_layers,
        scenario.q_lora_rank,
        scenario.kv_lora_rank,
        scenario.qk_nope_head_dim,
        scenario.qk_rope_head_dim,
        scenario.v_head_dim,
        rope_config,
        scenario.kv_cache_tokens_per_block,
        torch.device("cuda"),
        scenario.dtype,
        scenario.kv_cache_dtype,
        [127, 255],
        1,
        2,
        True,
        skip_correction_threshold=skip_correction_threshold,
    )


# FlashInfer MLA test: BF16 only, fewer combos since it's slower
flashinfer_scenarios = [
    Scenario(kv_cache_dtype=torch.bfloat16,
             num_layers=num_layers,
             kv_cache_tokens_per_block=tokens_per_block) for num_layers in [1]
]

flashinfer_context_sequence_lengths = [
    [10, 12, 5],
    [100, 300, 20, 10],
]


@pytest.mark.parametrize("scenario",
                         flashinfer_scenarios,
                         ids=lambda x: f"scenario: {x}")
@pytest.mark.parametrize("context_sequence_lengths",
                         flashinfer_context_sequence_lengths,
                         ids=lambda x: f"context_sequence_lengths: {x}")
@pytest.mark.parametrize("generation_seq_len_q", [1],
                         ids=lambda x: f"generation_seq_len_q: {x}")
@pytest.mark.parametrize("num_generation_steps", [10],
                         ids=lambda x: f"num_generation_steps: {x}")
@pytest.mark.parametrize("v2_kv_cache", [True, False],
                         ids=["v2_kv_cache", "v1_kv_cache"])
def test_attention_mla_flashinfer(scenario: Scenario,
                                  context_sequence_lengths: List[int],
                                  generation_seq_len_q: int,
                                  num_generation_steps: List[int],
                                  v2_kv_cache: bool):
    """Test FlashInfer MLA computation for both context and generation phases"""
    pytest.importorskip("flashinfer")
    if (not torch.cuda.is_available() or cuda_capability != (10, 0)):
        pytest.skip("FlashInfer MLA test only runs on SM100 (Blackwell)")

    num_heads = scenario.num_heads
    num_kv_heads = scenario.num_kv_heads
    q_lora_rank = scenario.q_lora_rank
    kv_lora_rank = scenario.kv_lora_rank
    qk_nope_head_dim = scenario.qk_nope_head_dim
    qk_rope_head_dim = scenario.qk_rope_head_dim
    v_head_dim = scenario.v_head_dim
    rope_config = RopeConfig(
        hidden_size=scenario.hidden_size,
        num_attention_heads=scenario.num_heads,
        rope_scaling={
            "beta_fast": scenario.rope_beta_fast,
            "beta_slow": scenario.rope_beta_slow,
            "factor": scenario.rope_factor,
            "mscale": scenario.rope_mscale,
            "mscale_all_dim": scenario.rope_mscale_all_dim,
            "original_max_position_embeddings":
            scenario.rope_original_max_position_embeddings,
            "type": scenario.rope_type,
        },
        max_position_embeddings=scenario.max_position_embeddings,
        rope_theta=scenario.rope_theta,
        qk_rope_head_dim=scenario.qk_rope_head_dim,
        model_type=scenario.model_type,
    )
    kv_cache_tokens_per_block = scenario.kv_cache_tokens_per_block
    num_layers = scenario.num_layers
    device = torch.device('cuda')
    dtype = scenario.dtype
    kv_cache_dtype = scenario.kv_cache_dtype

    _run_test_for_backend("FLASHINFER", num_heads, num_kv_heads, num_layers,
                          q_lora_rank, kv_lora_rank, qk_nope_head_dim,
                          qk_rope_head_dim, v_head_dim, rope_config,
                          kv_cache_tokens_per_block, device, dtype,
                          kv_cache_dtype, context_sequence_lengths,
                          generation_seq_len_q, num_generation_steps,
                          v2_kv_cache)


@pytest.mark.parametrize("v2_kv_cache", [True, False],
                         ids=["v2_kv_cache", "v1_kv_cache"])
def test_attention_mla_cute_dsl_autotune(
        v2_kv_cache: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover the CuTe DSL MLA decode AutoTuner path.

    The plain test_attention_mla runs with the autotuner off, so the op
    always takes the ``default_tactic`` (-1 sentinel) branch. This test
    drives the tuning path instead: a tuning-mode pass must profile the
    tactic space (split_kv and is_persistent tactic elements), and a
    subsequent serving-mode pass must reuse the tuned kernels without
    triggering any runtime ``cute.compile`` (a compile outside the tuning
    window stalls the serving loop). A final pass forces the ``choose_one``
    -1 sentinel at a non-power-of-2 batch and checks that the
    ``default_tactic`` fallback reuses a bucket-aligned compiled kernel.
    """
    from unittest import mock

    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() not in (100, 103):
        pytest.skip("CuTe DSL MLA decode requires SM100 or SM103")
    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("nvidia-cutlass-dsl is not installed")

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import \
        CuteDSLNVMlaDecodeBlackwellRunner

    monkeypatch.setenv("TLLM_FMHA_LIBS", "cute_dsl_mla,fallback")
    scenario = Scenario(kv_cache_dtype=torch.float8_e4m3fn,
                        num_layers=1,
                        kv_cache_tokens_per_block=tokens_per_block)
    rope_config = RopeConfig(
        hidden_size=scenario.hidden_size,
        num_attention_heads=scenario.num_heads,
        rope_scaling={
            "beta_fast": scenario.rope_beta_fast,
            "beta_slow": scenario.rope_beta_slow,
            "factor": scenario.rope_factor,
            "mscale": scenario.rope_mscale,
            "mscale_all_dim": scenario.rope_mscale_all_dim,
            "original_max_position_embeddings":
            scenario.rope_original_max_position_embeddings,
            "type": scenario.rope_type,
        },
        max_position_embeddings=scenario.max_position_embeddings,
        rope_theta=scenario.rope_theta,
        qk_rope_head_dim=scenario.qk_rope_head_dim,
        model_type=scenario.model_type,
    )

    def run_once(batch_size: int = 64) -> None:
        # Numerics vs the reference implementation are asserted inside.
        _run_test_for_backend("TRTLLM", scenario.num_heads,
                              scenario.num_kv_heads, scenario.num_layers,
                              scenario.q_lora_rank, scenario.kv_lora_rank,
                              scenario.qk_nope_head_dim,
                              scenario.qk_rope_head_dim, scenario.v_head_dim,
                              rope_config, scenario.kv_cache_tokens_per_block,
                              torch.device('cuda'), scenario.dtype,
                              scenario.kv_cache_dtype, [10] * batch_size, 1, 2,
                              v2_kv_cache)

    AutoTuner.get().clear_cache()
    CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache.clear()

    with autotune():
        run_once()

    tuned_ops = {key[0] for key in AutoTuner.get().profiling_cache.cache}
    assert any("cute_dsl_mla_decode" in str(op) for op in tuned_ops), (
        f"tuning-mode pass did not tune any cute_dsl_mla_decode op; "
        f"tuned ops: {tuned_ops}")

    kernel_keys = list(CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache)
    assert kernel_keys, "tuning-mode pass compiled no CuTe DSL MLA kernels"
    # Kernel-cache key layout: unique_id + (out_dtype, mma_qk, mma_pv,
    # use_workspace, is_persistent, has_kv_bounds, is_var_split_kv). split_kv
    # is a runtime argument and not part of the key. The runner offers only
    # the non-persistent schedule, so no persistent variant may be compiled.
    persistent_variants = {key[-3] for key in kernel_keys}
    assert persistent_variants == {
        False
    }, (f"expected only the non-persistent tactic to be profiled, "
        f"got {persistent_variants}")

    # Serving-mode pass: tuned tactics must be reused as-is -- any new
    # kernel_cache entry means a runtime cute.compile happened post-tuning.
    num_compiled = len(CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache)
    run_once()
    assert len(CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache) == \
        num_compiled, (
        "serving-mode pass cute.compiled new kernel variants after tuning: "
        f"{set(CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache) - set(kernel_keys)}"
    )

    # Fallback pass: serve a non-power-of-2 batch (65) with the AutoTuner
    # cache cleared, so ``choose_one`` misses and returns its -1 sentinel and
    # the op must take the ``default_tactic`` branch. The fallback rounds the
    # batch down to its tuning bucket (64), so it must land on a kernel
    # variant the tuning pass already compiled; deriving split_kv from the
    # raw batch could cute.compile a fresh variant in the serving loop.
    AutoTuner.get().clear_cache()
    fallback_calls = []
    orig_default_tactic = CuteDSLNVMlaDecodeBlackwellRunner.default_tactic

    def spying_default_tactic(self, batch_size: int):
        tactic = orig_default_tactic(self, batch_size)
        fallback_calls.append((self, batch_size, tactic))
        return tactic

    with mock.patch.object(CuteDSLNVMlaDecodeBlackwellRunner, "default_tactic",
                           spying_default_tactic):
        run_once(batch_size=65)

    assert fallback_calls, (
        "batch-65 serving pass never reached default_tactic: with the "
        "AutoTuner cache cleared, choose_one must miss and return its -1 "
        "sentinel")
    runner = fallback_calls[0][0]
    for _, batch_size, tactic in fallback_calls:
        assert batch_size == 65, (
            f"default_tactic saw batch {batch_size}, expected 65")
        assert tactic == runner.default_tactic(64), (
            f"batch-65 fallback tactic {tactic} does not match batch-64's "
            f"{runner.default_tactic(64)}")
    assert len(CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache) == \
        num_compiled, (
        "batch-65 default_tactic fallback cute.compiled new kernel variants "
        "instead of reusing a bucket-64 one from tuning: "
        f"{set(CuteDSLNVMlaDecodeBlackwellRunner.kernel_cache) - set(kernel_keys)}"
    )

    # The assertions above can hold even for an unbucketed fallback when this
    # GPU's occupancy makes split_kv(65) == split_kv(64), so also check the
    # bucketing itself with the occupancy ceiling pinned to a value where the
    # raw batch and its bucket disagree: with 91 blocks, batch 65 gives
    # split_kv 4 while bucket 64 gives 8.
    pinned_max_active_blocks = 91
    num_q_tiles = runner.get_num_q_tiles(runner.num_heads, runner.seq_len_q)
    bucket_split_kv = runner.get_default_split_kv(64, num_q_tiles,
                                                  pinned_max_active_blocks)
    raw_split_kv = runner.get_default_split_kv(65, num_q_tiles,
                                               pinned_max_active_blocks)
    assert bucket_split_kv != raw_split_kv, (
        f"pinned max_active_blocks {pinned_max_active_blocks} no longer "
        f"separates batch 65 from bucket 64 (split_kv {raw_split_kv} vs "
        f"{bucket_split_kv}); pick another value")
    with mock.patch.object(CuteDSLNVMlaDecodeBlackwellRunner,
                           "_cute_dsl_max_active_blocks",
                           pinned_max_active_blocks,
                           create=True):
        pinned_tactic = runner.default_tactic(65)
        assert pinned_tactic == runner.default_tactic(64), (
            f"default_tactic no longer buckets the batch: got {pinned_tactic} "
            f"for batch 65 vs {runner.default_tactic(64)} for batch 64")
        assert pinned_tactic[2] == bucket_split_kv, (
            f"expected bucket-64 split_kv {bucket_split_kv} with "
            f"max_active_blocks pinned to {pinned_max_active_blocks}, "
            f"got {pinned_tactic[2]}")


def _run_test_for_backend(backend_name,
                          num_heads,
                          num_kv_heads,
                          num_layers,
                          q_lora_rank,
                          kv_lora_rank,
                          qk_nope_head_dim,
                          qk_rope_head_dim,
                          v_head_dim,
                          rope_config,
                          kv_cache_tokens_per_block,
                          device,
                          dtype,
                          kv_cache_dtype,
                          context_sequence_lengths,
                          generation_seq_len_q,
                          num_generation_steps,
                          v2_kv_cache,
                          skip_correction_threshold: float = 0.0):
    AttentionCls = get_attention_backend(backend_name)
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

    # Set seed for reproducibility.
    torch.manual_seed(123)

    # Create inputs
    inputs_per_layer = []
    for layer_idx in range(num_layers):
        ctx_compressed_kv = torch.cat([
            torch.empty(
                [ctx_len, kv_lora_rank],
                dtype=dtype,
                device=device,
            ).uniform_(-1, 1) for ctx_len in context_sequence_lengths
        ])
        ctx_k_pe = torch.cat([
            torch.empty(
                [ctx_len, qk_rope_head_dim],
                dtype=dtype,
                device=device,
            ).uniform_(-1, 1) for ctx_len in context_sequence_lengths
        ])
        ctx_q = torch.cat([
            torch.empty(
                [ctx_len, num_heads * qk_head_dim],
                dtype=dtype,
                device=device,
            ).uniform_(-1, 1) for ctx_len in context_sequence_lengths
        ])
        ctx_kv = torch.cat([
            torch.empty(
                [ctx_len, num_kv_heads * (qk_nope_head_dim + v_head_dim)],
                dtype=dtype,
                device=device,
            ).uniform_(-1, 1) for ctx_len in context_sequence_lengths
        ])
        # ctx_v.stride(0) == num_kv_heads * (qk_nope_head_dim + v_head_dim)
        ctx_k_nope, ctx_v = ctx_kv.split(
            [num_kv_heads * qk_nope_head_dim, num_kv_heads * v_head_dim],
            dim=-1)
        ctx_k_nope = ctx_k_nope.view(-1, num_kv_heads, qk_nope_head_dim)
        ctx_k = torch.cat([
            ctx_k_nope,
            ctx_k_pe.view(-1, 1, qk_rope_head_dim).expand(-1, num_kv_heads, -1)
        ],
                          dim=-1)
        ctx_k = ctx_k.view(-1, num_kv_heads * qk_head_dim)

        gen_compressed_kv_list = [
            torch.cat([
                torch.empty(
                    [generation_seq_len_q, kv_lora_rank],
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1) for _ in context_sequence_lengths
            ]) for _ in range(num_generation_steps)
        ]
        gen_k_pe_list = [
            torch.cat([
                torch.empty(
                    [generation_seq_len_q, qk_rope_head_dim],
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1) for _ in context_sequence_lengths
            ]) for _ in range(num_generation_steps)
        ]
        gen_fused_q_list = [
            torch.cat([
                torch.empty(
                    [
                        generation_seq_len_q, num_heads *
                        (kv_lora_rank + qk_rope_head_dim)
                    ],
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1) for _ in context_sequence_lengths
            ]) for _ in range(num_generation_steps)
        ]
        gen_q_pe_list = [
            torch.cat([
                torch.empty(
                    [generation_seq_len_q, num_heads, qk_rope_head_dim],
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1) for _ in context_sequence_lengths
            ]) for _ in range(num_generation_steps)
        ]

        inputs = {
            "ctx_compressed_kv": ctx_compressed_kv,
            "ctx_k_pe": ctx_k_pe,
            "ctx_q": ctx_q,
            "ctx_k": ctx_k,
            "ctx_v": ctx_v,
            "gen_compressed_kv_list": gen_compressed_kv_list,
            "gen_k_pe_list": gen_k_pe_list,
            "gen_fused_q_list": gen_fused_q_list,
            "gen_q_pe_list": gen_q_pe_list,
        }
        inputs_per_layer.append(inputs)
        print(f"context sequence lengths: {context_sequence_lengths}")
        for key, val in inputs.items():
            if key.endswith("_list"):
                print(f"{key}: [{val[0].shape}] * {len(val)}")
            else:
                assert isinstance(val, torch.Tensor)
                print(f"{key}: {val.shape}")

    rope_cos_sin = torch.tensor(
        RopeEmbeddingUtils.create_sinusoidal_positions_yarn(
            rope_config.max_position_embeddings,
            rope_config.qk_rope_head_dim,
            rope_config.rope_theta,
            rope_config.rope_scaling['factor'],
            rope_config.rope_scaling['original_max_position_embeddings'],
            rope_config.rope_scaling['beta_fast'],
            rope_config.rope_scaling['beta_slow'],
            rope_config.rope_scaling['mscale'],
            rope_config.rope_scaling['mscale_all_dim'],
        )[1],
        dtype=torch.float32,
        device=device,
    ).reshape(rope_config.max_position_embeddings, -1, 2).transpose(-2, -1)

    # Setup attention module and metadata
    pos_embd_params = PositionalEmbeddingParams(
        type=PositionEmbeddingType.yarn,
        rope=RopeParams.from_config(rope_config),
        is_neox=False,
    )
    mla_params = MLAParams(
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        predicted_tokens_per_seq=1,
    )

    def yarn_get_mscale(scale=1, mscale=1):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    mscale_all_dim = pos_embd_params.rope.mscale_all_dim
    scaling_factor = pos_embd_params.rope.scale
    mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
    q_scaling = 1.0 / (mscale * mscale)

    quant_config = None
    if kv_cache_dtype == torch.float8_e4m3fn:
        quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8.value)
    ctx_layers = [
        AttentionCls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            head_dim=qk_head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=quant_config,
            q_scaling=q_scaling,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            skip_correction_threshold=skip_correction_threshold,
        ) for layer_idx in range(num_layers)
    ]
    gen_layers = [
        AttentionCls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            head_dim=kv_lora_rank + qk_rope_head_dim,
            num_kv_heads=1,
            quant_config=quant_config,
            q_scaling=q_scaling,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            skip_correction_threshold=skip_correction_threshold,
        ) for layer_idx in range(num_layers)
    ]

    # NOTE: set up metadata, refer to tensorrt_llm/_torch/pyexecutor/model_engine.py
    # all layers share the same metadata
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    max_tokens = (
        max_context_sequence_length +
        (num_generation_steps + 1) * generation_seq_len_q +
        kv_cache_tokens_per_block - 1
    ) // kv_cache_tokens_per_block * kv_cache_tokens_per_block * max_num_contexts
    kv_cache_cls = KVCacheManagerV2 if v2_kv_cache else KVCacheManager
    kv_cache_manager = kv_cache_cls(
        KvCacheConfig(
            max_tokens=max_tokens,
            enable_block_reuse=False,
        ),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
        num_layers=num_layers,
        num_kv_heads=1,
        head_dim=kv_lora_rank + qk_rope_head_dim,
        tokens_per_block=kv_cache_tokens_per_block,
        max_seq_len=max(context_sequence_lengths) +
        (num_generation_steps + 1) * generation_seq_len_q,
        max_batch_size=len(context_sequence_lengths),
        mapping=mapping,
        dtype=str_dtype_to_binding(torch_dtype_to_str(kv_cache_dtype)),
    )
    try:
        request_list = []
        for req_id, ctx_len in enumerate(context_sequence_lengths):
            req = LlmRequest(
                request_id=req_id,
                max_new_tokens=num_generation_steps + 1,
                input_tokens=[1] * ctx_len,
                sampling_config=SamplingConfig(
                    SamplingParams()._get_sampling_config()),
                is_streaming=False,
            )
            beam_width = 1
            request_list.append(req)
            if isinstance(kv_cache_manager, KVCacheManagerV2):
                kv_cache = kv_cache_manager._create_kv_cache(req_id, None, None)
                success = kv_cache.resume(
                    torch.cuda.current_stream().cuda_stream)
                assert success, f"Failed to resume KV cache for request {req_id}"
                kv_cache.capacity = ctx_len
            else:
                kv_cache_manager.impl.add_sequence_batch(
                    [(req_id, ctx_len, beam_width)], [req])
        attn_metadata = AttentionCls.Metadata(
            seq_lens=torch.tensor(context_sequence_lengths, dtype=torch.int),
            request_ids=list(range(len(context_sequence_lengths))),
            max_num_requests=len(context_sequence_lengths),
            num_contexts=len(context_sequence_lengths),
            prompt_lens=context_sequence_lengths,
            max_num_tokens=sum(context_sequence_lengths),
            kv_cache_manager=kv_cache_manager,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[0 for _ in context_sequence_lengths],
            ),
            mapping=mapping,
        )
        attn_metadata.prepare()

        # run forward for each step and each layer
        latent_cache_ref_all_list = [None for _ in range(num_layers)]
        for step in range(num_generation_steps + 1):
            if step > 0:
                for req_id in range(len(context_sequence_lengths)):
                    for _ in range(generation_seq_len_q):
                        if isinstance(kv_cache_manager, KVCacheManagerV2):
                            kv_cache = kv_cache_manager.kv_cache_map[req_id]
                            kv_cache.capacity += 1
                        else:
                            kv_cache_manager.impl.add_token(req_id)
                gen_metadata_kwargs = dict(
                    seq_lens=torch.tensor([generation_seq_len_q] *
                                          len(context_sequence_lengths),
                                          dtype=torch.int),
                    request_ids=list(range(len(context_sequence_lengths))),
                    max_num_requests=len(context_sequence_lengths),
                    num_contexts=0,
                    prompt_lens=context_sequence_lengths,
                    max_num_tokens=max(
                        sum(context_sequence_lengths),
                        generation_seq_len_q * len(context_sequence_lengths),
                    ),
                    kv_cache_manager=kv_cache_manager,
                    kv_cache_params=KVCacheParams(
                        use_cache=True,
                        num_cached_tokens_per_seq=[
                            ctx_len + (step - 1) * generation_seq_len_q
                            for ctx_len in context_sequence_lengths
                        ],
                    ),
                    mapping=mapping,
                )
                if backend_name == "TRTLLM":
                    gen_metadata_kwargs["enable_flash_mla"] = (
                        cuda_capability == (9, 0))
                attn_metadata = AttentionCls.Metadata(**gen_metadata_kwargs)
                attn_metadata.prepare()
                if (backend_name == "TRTLLM" and generation_seq_len_q > 1
                        and cuda_capability == (12, 0)):
                    # SM120 verifies MTP drafts with the XQA MLA kernel.
                    attn_metadata.update_spec_dec_param(
                        batch_size=len(context_sequence_lengths),
                        is_spec_decoding_enabled=True,
                        is_spec_dec_tree=False,
                        is_spec_dec_dynamic_tree=False,
                        max_draft_len=generation_seq_len_q - 1,
                        max_total_draft_tokens=generation_seq_len_q - 1,
                    )
            for layer_idx in range(num_layers):
                print(
                    f"--------------------------------step {step} layer {layer_idx} start--------------------------------"
                )
                if step == 0:
                    q = inputs_per_layer[layer_idx]["ctx_q"]
                    k = inputs_per_layer[layer_idx]["ctx_k"]
                    v = inputs_per_layer[layer_idx]["ctx_v"]
                    # Reuse the layer-count scenarios to cover both V layouts without
                    # adding cases: one layer uses compact V, multiple layers use
                    # the joint-projection view. Preserve both layouts if the
                    # layer-count parametrization changes.
                    if num_layers == 1:
                        v = v.contiguous()
                    compressed_kv = inputs_per_layer[layer_idx][
                        "ctx_compressed_kv"]
                    k_pe = inputs_per_layer[layer_idx]["ctx_k_pe"]
                    latent_cache = torch.cat([compressed_kv, k_pe], dim=-1)
                    # q/k will be modified in the forward pass, so we need to clone them
                    if backend_name == "FLASHINFER":
                        # FlashInfer MLA does not fuse RoPE; pre-apply it here.
                        ctx_positions = [
                            pos for ctx_len in context_sequence_lengths
                            for pos in range(ctx_len)
                        ]
                        q_fwd = q.clone().view(-1, num_heads, qk_head_dim)
                        q_fwd[..., qk_nope_head_dim:] = apply_mla_rope(
                            q_fwd[..., qk_nope_head_dim:], ctx_positions,
                            rope_cos_sin)
                        q_fwd = q_fwd.view(-1, num_heads * qk_head_dim)
                        k_fwd = k.clone().view(-1, num_kv_heads, qk_head_dim)
                        k_fwd[..., qk_nope_head_dim:] = apply_mla_rope(
                            k_fwd[..., qk_nope_head_dim:], ctx_positions,
                            rope_cos_sin)
                        k_fwd = k_fwd.view(-1, num_kv_heads * qk_head_dim)
                        lc_kpe = latent_cache[:, kv_lora_rank:].unsqueeze(1)
                        lc_kpe_rope = apply_mla_rope(lc_kpe, ctx_positions,
                                                     rope_cos_sin).squeeze(1)
                        latent_cache_fwd = torch.cat(
                            [latent_cache[:, :kv_lora_rank], lc_kpe_rope],
                            dim=-1)
                    else:
                        q_fwd = q.clone()
                        k_fwd = k.clone()
                        latent_cache_fwd = latent_cache
                    result = ctx_layers[layer_idx].forward(
                        q_fwd,
                        k_fwd,
                        v,
                        attn_metadata,
                        attention_input_type=AttentionInputType.context_only,
                        latent_cache=latent_cache_fwd,
                    )
                    ref_result, latent_cache_ref = calculate_ref_result_ctx(
                        q,
                        k,
                        v,
                        compressed_kv,
                        k_pe,
                        rope_cos_sin,
                        num_heads,
                        num_kv_heads,
                        qk_nope_head_dim,
                        qk_rope_head_dim,
                        v_head_dim,
                        context_sequence_lengths,
                        q_scaling,
                    )
                    latent_cache_ref_all_list[layer_idx] = latent_cache_ref
                    for req in request_list:
                        req.state = LlmRequestState.GENERATION_IN_PROGRESS
                else:
                    fused_q = inputs_per_layer[layer_idx]["gen_fused_q_list"][
                        step - 1]
                    q_pe = inputs_per_layer[layer_idx]["gen_q_pe_list"][step -
                                                                        1]
                    compressed_kv = inputs_per_layer[layer_idx][
                        "gen_compressed_kv_list"][step - 1]
                    k_pe = inputs_per_layer[layer_idx]["gen_k_pe_list"][step -
                                                                        1]
                    latent_cache = torch.cat([compressed_kv, k_pe], dim=-1)

                    if backend_name == "FLASHINFER":
                        # FlashInfer MLA does not fuse RoPE; pre-apply before
                        # appending to the KV cache.  Keep original q_pe and
                        # latent_cache intact for the reference calculation
                        # (calculate_ref_result_gen applies RoPE internally).
                        gen_positions = [
                            ctx_len + (step - 1) * generation_seq_len_q + i
                            for ctx_len in context_sequence_lengths
                            for i in range(generation_seq_len_q)
                        ]
                        q_pe_for_gen = apply_mla_rope(q_pe, gen_positions,
                                                      rope_cos_sin)
                        lc_kpe = latent_cache[:, kv_lora_rank:].unsqueeze(1)
                        lc_kpe_rope = apply_mla_rope(lc_kpe, gen_positions,
                                                     rope_cos_sin).squeeze(1)
                        latent_cache_for_gen = torch.cat(
                            [latent_cache[:, :kv_lora_rank], lc_kpe_rope],
                            dim=-1)
                        # Copy RoPE'd q_pe into the rope portion of fused_q
                        num_tokens = fused_q.size(0)
                        fused_q_3d = fused_q.view(
                            num_tokens, num_heads,
                            kv_lora_rank + qk_rope_head_dim)
                        fused_q_3d[..., kv_lora_rank:].copy_(q_pe_for_gen)

                        result = gen_layers[layer_idx].forward(
                            fused_q,
                            None,
                            None,
                            attn_metadata,
                            attention_input_type=AttentionInputType.
                            generation_only,
                            latent_cache=latent_cache_for_gen,
                        )
                    else:
                        q_pe_for_gen = q_pe
                        latent_cache_for_gen = latent_cache

                        num_tokens = fused_q.size(0)
                        num_seqs = len(context_sequence_lengths)
                        cu_q_seqlens = torch.empty(num_seqs + 1,
                                                   dtype=torch.int32,
                                                   device=fused_q.device)
                        cu_kv_seqlens = torch.empty(num_seqs + 1,
                                                    dtype=torch.int32,
                                                    device=fused_q.device)
                        fmha_scheduler_counter = torch.empty(
                            1, dtype=torch.uint32, device=fused_q.device)
                        layer = gen_layers[layer_idx]
                        assert isinstance(layer, mla_module.TrtllmAttention)
                        if layer.has_fp8_kv_cache:
                            mla_bmm1_scale = torch.empty(2,
                                                         dtype=torch.float32,
                                                         device=fused_q.device)
                            mla_bmm2_scale = torch.empty(1,
                                                         dtype=torch.float32,
                                                         device=fused_q.device)
                            quant_q_buffer = torch.empty(
                                num_tokens,
                                num_heads * (kv_lora_rank + qk_rope_head_dim),
                                dtype=torch.uint8,
                                device=fused_q.device)
                        else:
                            mla_bmm1_scale = None
                            mla_bmm2_scale = None
                            quant_q_buffer = None

                        layer.mla_rope_generation(
                            fused_q, q_pe_for_gen, latent_cache_for_gen,
                            attn_metadata, cu_q_seqlens, cu_kv_seqlens,
                            fmha_scheduler_counter, mla_bmm1_scale,
                            mla_bmm2_scale, quant_q_buffer)

                        result = gen_layers[layer_idx].forward(
                            fused_q,
                            None,
                            None,
                            attn_metadata,
                            attention_input_type=AttentionInputType.
                            generation_only,
                            latent_cache=latent_cache,
                            q_pe=q_pe,
                            cu_q_seqlens=cu_q_seqlens,
                            cu_kv_seqlens=cu_kv_seqlens,
                            fmha_scheduler_counter=fmha_scheduler_counter,
                            mla_bmm1_scale=mla_bmm1_scale,
                            mla_bmm2_scale=mla_bmm2_scale,
                            quant_q_buffer=quant_q_buffer,
                        )
                    ref_result, latent_cache_ref = calculate_ref_result_gen(
                        fused_q,
                        q_pe,
                        compressed_kv,
                        k_pe,
                        latent_cache_ref_all_list[layer_idx],
                        rope_cos_sin,
                        num_heads,
                        kv_lora_rank,
                        qk_nope_head_dim,
                        qk_rope_head_dim,
                        [
                            ctx_len + (step - 1) * generation_seq_len_q
                            for ctx_len in context_sequence_lengths
                        ],
                        q_scaling,
                    )
                    latent_cache_ref_all_list[layer_idx] = latent_cache_ref
                # Compare results
                print(
                    f"{backend_name} output mean: {result.abs().mean().item()}, max: {result.abs().max().item()}"
                )
                print(
                    f"Reference output mean: {ref_result.abs().mean().item()}, max: {ref_result.abs().max().item()}"
                )
                print(
                    f"Difference mean: {(result - ref_result).abs().mean().item()}, max: {(result - ref_result).abs().max().item()}"
                )

                # Assert results are close
                atol, rtol = accuracy_dict[kv_cache_dtype]
                assert torch.allclose(result, ref_result, atol=atol, rtol=rtol), \
                    f"Results for MLA in {backend_name} backend don't match reference implementation at layer {layer_idx} in step {step}"

                print(
                    f"Test for MLA in {backend_name} backend passed at layer {layer_idx} in step {step}"
                )
                print(
                    f"--------------------------------step {step} layer {layer_idx} end--------------------------------"
                )

        print(f"Test for MLA in {backend_name} backend passed")
    finally:
        kv_cache_manager.shutdown()


# ---------------------------------------------------------------------------
# The MLA FMHA prefixes must follow post-`prepare()` edits to the lengths.
#
# `mla_cu_q_rows` / `mla_cu_kv_seqlens` replace a per-layer in-kernel scan, so they
# are built once and reused across the 60+ MLA layers of an iteration. What makes
# that unsafe is that spec-dec and the overlap scheduler rewrite the lengths
# *after* `prepare()` and *in place on the device*:
#
#   eagle3.py:1110      `_seq_lens[:batch].fill_(1)`      (q_len 4 -> 1 for drafts)
#   eagle3.py:1122      `kv_lens_cuda -= draft - accepted`
#   mtp.py:880          `_seq_lens[nc:] -= 1`
#   model_engine.py:3388 `kv_lens_cuda += previous_kv_lens_offsets_cuda`
#
# so a host snapshot taken in `prepare()` sees none of it, and FMHA gets request
# boundaries that disagree with the packed Q/KV. These tests pin the two properties
# that make the reuse safe: the invalidation hooks fire, and the rebuild reads the
# device tensors rather than a host mirror.
# Merged from test_mla_scheduler_buffers.py.
# ---------------------------------------------------------------------------

NUM_HEADS = 128


class _Prefixes:
    """The state `mla_prepare_*` touches, with the real methods bound to it.

    Deliberately not a full `TrtllmAttentionMetadata`: that needs a KV cache
    manager and a resource pool, none of which these methods read. Binding the
    production functions keeps this a test of the shipped code rather than of a
    reimplementation.
    """

    # Bind the unbound functions so any edit to them is exercised here.
    mla_prepare_scheduler_buffers = TrtllmAttentionMetadata.mla_prepare_scheduler_buffers
    mla_prepare_ctx_cu_seqlens = TrtllmAttentionMetadata.mla_prepare_ctx_cu_seqlens
    _invalidate_mla_scheduler_buffers = TrtllmAttentionMetadata._invalidate_mla_scheduler_buffers
    on_update_kv_lens = TrtllmAttentionMetadata.on_update_kv_lens
    update_for_spec_dec = TrtllmAttentionMetadata.update_for_spec_dec
    token_major_gen_view = TrtllmAttentionMetadata.token_major_gen_view
    is_ragged_verify = TrtllmAttentionMetadata.is_ragged_verify
    # The hooks also read the ragged row state; every step here is uniform.
    ragged_verify_lens = None
    enable_ragged_verification = False
    _attn_num_rows = 0

    def __init__(self, q_lens, kv_lens, num_contexts=0):
        device = torch.device("cuda")
        self.num_contexts = num_contexts
        self.num_seqs = len(q_lens)
        self.seq_lens_cuda = torch.tensor(q_lens,
                                          dtype=torch.int32,
                                          device=device)
        self.kv_lens_cuda = torch.tensor(kv_lens,
                                         dtype=torch.int32,
                                         device=device)
        size = self.num_seqs + 1
        self.mla_cu_q_rows = torch.zeros(size, dtype=torch.int32, device=device)
        self.mla_cu_kv_seqlens = torch.zeros(size,
                                             dtype=torch.int32,
                                             device=device)
        self.mla_ctx_cu_q_seqlens = torch.zeros(size,
                                                dtype=torch.int32,
                                                device=device)
        # The hooks also read `enable_flash_mla` and `mixed_precision_staging`.
        self.enable_flash_mla = False
        self.mixed_precision_staging = None
        # _invalidate_mla_scheduler_buffers consults these before recomputing
        # the per-locality-domain splits; False short-circuits that branch.
        self.locality_domain_enabled = False
        self.locality_domain_cute_dsl_mla_split_plans = None
        self.kv_cache_manager = None
        self.request_ids = None
        self._invalidate_mla_scheduler_buffers()

    def rebuild(self):
        cu_q, cu_kv = self.mla_prepare_scheduler_buffers(NUM_HEADS)
        return cu_q.tolist(), cu_kv.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_q_rows_follow_a_spec_dec_query_length_change():
    """MTP3 verify pass runs q_len 4; the draft sub-steps run 3, then 1.

    Without the invalidation the second call returns the first call's prefixes,
    because the validity flag used to be reset only in `prepare()`.
    """
    state = _Prefixes(q_lens=[4, 4], kv_lens=[100, 200])
    cu_q, _ = state.rebuild()
    assert cu_q == [0, 4 * NUM_HEADS, 8 * NUM_HEADS]

    # What MTPWorker.change_attn_metadata does to the generation rows.
    state.seq_lens_cuda -= 1
    assert state.rebuild(
    )[0] == cu_q, "no rebuild is expected until a hook fires"

    state.update_for_spec_dec()
    assert state.rebuild()[0] == [0, 3 * NUM_HEADS, 6 * NUM_HEADS]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_kv_prefix_follows_an_in_place_device_kv_len_change():
    """The overlap scheduler bumps `kv_lens_cuda` on device, never the host copy.

    A host-derived prefix cannot see this, which is why the rebuild reads
    `kv_lens_cuda` directly.
    """
    state = _Prefixes(q_lens=[1, 1], kv_lens=[100, 200])
    assert state.rebuild()[1] == [0, 100, 300]

    state.kv_lens_cuda += torch.tensor([3, 5], dtype=torch.int32, device="cuda")
    state.on_update_kv_lens()
    assert state.rebuild()[1] == [0, 103, 308]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_partial_acceptance_differs_per_request():
    """Acceptance is per request, so a uniform q_len is not a safe assumption."""
    state = _Prefixes(q_lens=[4, 4, 4], kv_lens=[100, 200, 300])
    state.rebuild()

    state.seq_lens_cuda.copy_(
        torch.tensor([1, 3, 4], dtype=torch.int32, device="cuda"))
    state.update_for_spec_dec()
    cu_q, _ = state.rebuild()
    assert cu_q == [0, 1 * NUM_HEADS, 4 * NUM_HEADS, 8 * NUM_HEADS]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_context_prefix_counts_tokens_not_rows():
    """`mla_ctx_cu_q_seqlens` feeds the Q RoPE fold, which is indexed by token."""
    state = _Prefixes(q_lens=[5, 3, 7], kv_lens=[5, 3, 7], num_contexts=3)
    assert state.mla_prepare_ctx_cu_seqlens().tolist() == [0, 5, 8, 15]

    state.seq_lens_cuda.copy_(
        torch.tensor([2, 3, 7], dtype=torch.int32, device="cuda"))
    state.on_update_kv_lens()
    assert state.mla_prepare_ctx_cu_seqlens().tolist() == [0, 2, 5, 12]


# ---------------------------------------------------------------------------
# Ragged verification on the dense metadata: generation request i verifies
# verify_lens[i] query tokens, and the MLA ops are handed one row per token.
# ---------------------------------------------------------------------------


def _ragged_metadata(monkeypatch, seq_lens, num_contexts, verify_lens):
    """A `TrtllmAttentionMetadata` holding only what the ragged rows read.

    Built through `__new__` and allocated on the host: the rows are a layout,
    and neither a KV cache manager nor a device takes part in building it.
    """

    def allocate(buffers, shape, *, cache_name, dtype, capture_graph):
        return torch.zeros(shape, dtype=dtype)

    metadata = TrtllmAttentionMetadata.__new__(TrtllmAttentionMetadata)
    metadata._seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
    metadata._num_contexts = num_contexts
    metadata._num_ctx_tokens = sum(seq_lens[:num_contexts])
    metadata._num_tokens = sum(seq_lens)
    metadata.max_num_sequences = len(seq_lens)
    metadata.cuda_graph_buffers = None
    metadata.kv_cache_manager = types.SimpleNamespace(num_pools=1,
                                                      max_blocks_per_seq=2)
    metadata.get_empty = allocate
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.trtllm.prefer_pinned",
        lambda: False)
    metadata.enable_ragged_verification = True
    # update_spec_dec_param() announces the draft ceiling that sizes the rows.
    metadata._reserve_ragged_verification_rows(5)
    metadata.ragged_verify_lens = verify_lens
    return metadata


def _prepare_ragged_rows(monkeypatch, num_contexts):
    """One optional context request, then requests verifying 2 and 4 tokens."""
    context = [3] if num_contexts else []
    metadata = _ragged_metadata(monkeypatch, context + [2, 4], num_contexts,
                                [2, 4])
    num_seqs = num_contexts + 2
    metadata.prompt_lens_cpu = torch.tensor(context + [100, 200],
                                            dtype=torch.int32)
    block_offsets = torch.arange(num_seqs * 4, dtype=torch.int32)
    metadata.kv_cache_block_offsets = block_offsets.reshape(1, num_seqs, 2, 2)
    # What prepare() hands the builders: KV lengths without the extra tokens.
    kv_lens = torch.tensor(context + [102, 204], dtype=torch.int32)
    metadata._prepare_ragged_row_kv_lens(kv_lens)
    metadata._prepare_token_major_gen_rows(kv_lens)
    return metadata, context, kv_lens


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_contexts", [0, 1])
def test_ragged_rows_present_one_row_per_generation_token(
        monkeypatch, num_contexts):
    """A row carries its token's causal KV extent and its request's blocks."""
    metadata, context, _ = _prepare_ragged_rows(monkeypatch, num_contexts)

    rows = [101, 102, 201, 202, 203, 204]
    assert metadata.ragged_row_kv_lens(6).tolist() == rows
    assert metadata.row_req_idx_cuda[:6].tolist() == [0, 0, 1, 1, 1, 1]

    view = metadata.token_major_gen_view()
    assert view.num_rows == num_contexts + 6
    # The static ceiling: (2 + draft ceiling) rows for every sequence.
    assert view.max_num_rows == (num_contexts + 2) * 7
    assert view.sequence_length.tolist() == context + rows
    assert view.host_past_key_value_lengths.tolist() == context + rows
    # One query token per generation row; a context row keeps its length.
    assert view.host_context_lengths.tolist() == context + [1] * 6
    assert view.prompt_lens_cuda.tolist() == context + [1] * 6
    assert view.host_request_types.tolist() == [0] * num_contexts + [1] * 6
    row_requests = (list(range(num_contexts)) + [num_contexts] * 2 +
                    [num_contexts + 1] * 4)
    assert metadata.attn_row_req_idx_cuda[:view.num_rows].tolist(
    ) == row_requests
    assert torch.equal(view.kv_cache_block_offsets,
                       metadata.kv_cache_block_offsets[:, row_requests])
    assert metadata.num_seqs == num_contexts + 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_contexts", [0, 1])
def test_ragged_rows_follow_the_overlap_kv_len_correction(
        monkeypatch, num_contexts):
    """`on_update_kv_lens` rebuilds the row extents on device, in place."""
    metadata, context, kv_lens = _prepare_ragged_rows(monkeypatch, num_contexts)
    q_prefix, kv_prefix = metadata.mla_prepare_scheduler_buffers(NUM_HEADS)
    assert q_prefix.tolist() == [NUM_HEADS * row for row in range(7)]
    assert kv_prefix.tolist() == [0, 101, 203, 404, 606, 809, 1013]

    view = metadata.token_major_gen_view()
    # The overlap scheduler found 3 and 6 fewer accepted tokens than assumed.
    metadata.kv_lens_cuda = kv_lens.clone()
    metadata.kv_lens_cuda[num_contexts:] -= torch.tensor([3, 6],
                                                         dtype=torch.int32)
    metadata.on_update_kv_lens()

    rows = [98, 99, 195, 196, 197, 198]
    assert metadata.ragged_row_kv_lens(6).tolist() == rows
    # The view taken before the correction reads the same storage.
    assert view.sequence_length.tolist() == context + rows
    q_prefix, kv_prefix = metadata.mla_prepare_scheduler_buffers(NUM_HEADS)
    assert q_prefix.tolist() == [NUM_HEADS * row for row in range(7)]
    assert kv_prefix.tolist() == [0, 98, 197, 392, 588, 785, 983]


@pytest.mark.cpu_only
def test_uniform_step_keeps_the_request_major_presentation(monkeypatch):
    """Without verify windows the allocated rows stay out of the way."""
    metadata = _ragged_metadata(monkeypatch, [2, 2], 0, None)
    assert metadata.token_major_gen_view() is None
    assert metadata.ragged_row_kv_lens(4) is None


@pytest.mark.cpu_only
def test_ragged_rows_reject_kv_caches_with_page_tables_of_their_own(
        monkeypatch):
    """The rows expand the block offsets only."""
    metadata = _ragged_metadata(monkeypatch, [2, 2], 0, None)
    metadata.fp4_mla_state = None
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version",
        lambda: 100)
    metadata._validate_ragged_verification_support()

    manager = metadata.kv_cache_manager
    manager.mixed_precision_high_layers = {0: 1}
    manager.mixed_precision_low_dtype = "nvfp4"
    manager.mixed_precision_high_dtype = "fp8"
    with pytest.raises(ValueError, match="NVFP4 or mixed-precision KV cache"):
        metadata._validate_ragged_verification_support()

    manager.mixed_precision_high_layers = None
    metadata.fp4_mla_state = object()
    with pytest.raises(ValueError, match="NVFP4 or mixed-precision KV cache"):
        metadata._validate_ragged_verification_support()

    # Metadata without the rows is not concerned.
    metadata.enable_ragged_verification = False
    metadata._validate_ragged_verification_support()


@pytest.mark.cpu_only
def test_ragged_rows_need_the_sm100_family_kernels(monkeypatch):
    """The other kernels verify drafts in spec-decoding mode, without the rows."""
    metadata = _ragged_metadata(monkeypatch, [2, 2], 0, None)
    metadata.fp4_mla_state = None
    sm_version = "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version"
    monkeypatch.setattr(sm_version, lambda: 90)
    with pytest.raises(ValueError, match="SM100-family attention kernels"):
        metadata._validate_ragged_verification_support()

    monkeypatch.setattr(sm_version, lambda: 103)
    metadata._validate_ragged_verification_support()

    # Metadata without the rows is not concerned.
    monkeypatch.setattr(sm_version, lambda: 90)
    metadata.enable_ragged_verification = False
    metadata._validate_ragged_verification_support()


@pytest.mark.cpu_only
def test_verify_windows_need_the_rows_allocated(monkeypatch):
    """Windows installed on metadata built without the rows are rejected."""
    metadata = _ragged_metadata(monkeypatch, [2, 2], 0, [2, 2])
    metadata.enable_ragged_verification = False
    with pytest.raises(RuntimeError,
                       match="without enabling ragged-verification buffers"):
        metadata._validate_ragged_verification()


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_contexts", [0, 1])
def test_ragged_rows_map_to_and_from_a_uniform_layout(monkeypatch,
                                                      num_contexts):
    """Past its window a request repeats its last row; its own rows map back."""
    metadata, _, _ = _prepare_ragged_rows(monkeypatch, num_contexts)
    metadata._seq_lens_cuda = metadata._seq_lens.clone()
    metadata._num_generations = 2

    # Requests verifying 2 and 4 tokens, in a layout of 4 rows per request.
    source_rows, kept_rows = metadata.ragged_uniform_rows(4)
    assert source_rows.tolist() == [0, 1, 1, 1, 2, 3, 4, 5]
    assert kept_rows.tolist() == [0, 1, 4, 5, 6, 7]


@pytest.mark.cpu_only
def test_cross_attention_copy_drops_the_ragged_state():
    """Ragged verification is a target self-attention capability."""
    with mock.patch.object(TrtllmAttentionMetadata, "_post_init_with_buffers"):
        metadata = TrtllmAttentionMetadata(max_num_requests=2,
                                           max_num_tokens=16,
                                           enable_ragged_verification=True)
        metadata.ragged_verify_lens = [2, 4]
        cross = copy.copy(metadata)
        # Distinct query and KV lengths are what make metadata cross-attention.
        cross._seq_lens = torch.tensor([2, 4], dtype=torch.int32)
        cross._seq_lens_kv = torch.tensor([7, 7], dtype=torch.int32)
        cross.__post_init__()

    assert cross.is_cross
    assert not cross.enable_ragged_verification
    assert cross.ragged_verify_lens is None
    assert metadata.enable_ragged_verification
    assert metadata.ragged_verify_lens == [2, 4]


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_contexts", [0, 1])
def test_device_selected_windows_replace_the_host_split(monkeypatch,
                                                        num_contexts):
    """Device re-ranking moves a token between requests; the rows follow."""
    metadata, context, kv_lens = _prepare_ragged_rows(monkeypatch, num_contexts)
    view = metadata.token_major_gen_view()
    metadata._seq_lens_cuda = metadata._seq_lens.clone()

    # The host split verified 2 and 4 tokens; the device ranks 3 and 3.
    metadata.apply_device_ragged_layout(
        verify_lens=torch.tensor([3, 3], dtype=torch.int32),
        req_idx=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long),
        kv_correction=torch.tensor([-2, -1, 0, -2, -1, 0], dtype=torch.int32),
    )
    metadata.kv_lens_cuda = kv_lens.clone()
    metadata.kv_lens_cuda[num_contexts:] += torch.tensor([1, -1],
                                                         dtype=torch.int32)
    metadata.on_update_kv_lens()

    assert metadata.seq_lens_cuda.tolist() == context + [3, 3]
    rows = [101, 102, 103, 201, 202, 203]
    assert metadata.ragged_row_kv_lens(6).tolist() == rows
    assert view.sequence_length.tolist() == context + rows
    row_requests = (list(range(num_contexts)) + [num_contexts] * 3 +
                    [num_contexts + 1] * 3)
    assert metadata.attn_row_req_idx_cuda[:view.num_rows].tolist(
    ) == row_requests
    assert torch.equal(view.kv_cache_block_offsets,
                       metadata.kv_cache_block_offsets[:, row_requests])


@pytest.mark.cpu_only
def test_device_window_mode_bounds_the_host_kv_extents(monkeypatch):
    """Until the device picks the windows, the host assumes the widest one."""
    metadata = _ragged_metadata(monkeypatch, [3, 2, 4], 1, [2, 4])
    metadata._seq_lens_kv = None
    metadata.kv_lens = torch.tensor([3, 102, 204], dtype=torch.int32)
    kv_lens = metadata.kv_lens.clone()

    # Host-selected windows are final: the lengths pass through untouched.
    assert metadata._prepare_device_window_kv_lens(kv_lens) is kv_lens

    metadata.device_windows_mode = True
    bounded = metadata._prepare_device_window_kv_lens(kv_lens)
    # The anchor and all 5 drafts for a generation request; context unchanged.
    assert bounded.tolist() == [3, 106, 206]
    assert kv_lens.tolist() == [3, 102, 204]
    assert metadata.kv_lens.tolist() == [3, 106, 206]


@pytest.mark.cpu_only
def test_device_selected_windows_need_a_ragged_step(monkeypatch):
    """A uniform step has no rows for the device to re-rank."""
    metadata = _ragged_metadata(monkeypatch, [2, 4], 0, None)
    with pytest.raises(RuntimeError,
                       match="requires enabled ragged verification"):
        metadata.apply_device_ragged_layout(torch.tensor([2]),
                                            torch.tensor([0, 0]),
                                            torch.tensor([-1, 0]))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping_override,backend,cp_size,sparse,rejected",
    [
        (False, "FLASHINFER", 2, False, True),
        (False, "VANILLA", 2, False, True),
        (False, "TRTLLM", 2, False, False),
        (True, "FLASHINFER", 2, False, True),
        (True, "TRTLLM", 2, False, False),
        (False, "FLASHINFER", 1, False, False),
        (False, "FLASHINFER", 2, True, False),
    ],
)
def test_mla_helix_backend_validation(monkeypatch, mapping_override, backend,
                                      cp_size, sparse, rejected):
    """Reject unsupported dense Helix backends before allocating projections."""
    mapping = Mapping(world_size=cp_size,
                      cp_size=cp_size,
                      cp_config={"cp_type": "HELIX"})
    config = mla_module.ModelConfig(
        mapping=Mapping() if mapping_override else mapping,
        attn_backend=backend,
    )
    hooks = types.SimpleNamespace() if sparse else None
    monkeypatch.setattr(mla_module, "get_sparse_mla_hooks", lambda _: hooks)
    # Stop accepted configurations before projection/backend allocation.
    quant_config = mock.Mock(side_effect=RuntimeError("quantization setup"))
    monkeypatch.setattr(mla_module.ModelConfig, "get_quant_config",
                        quant_config)
    expected_error = NotImplementedError if rejected else RuntimeError
    expected_message = "Dense MLA.*TRTLLM" if rejected else "quantization setup"
    with pytest.raises(expected_error, match=expected_message):
        mla_module.MLA(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            q_lora_rank=32,
            kv_lora_rank=32,
            predicted_tokens_per_seq=1,
            max_position_embeddings=128,
            bias=False,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams(dim=8, max_positions=128),
            ),
            config=config,
            mapping_with_cp=mapping if mapping_override else None,
        )
    assert quant_config.call_count == (0 if rejected else 1)


def _context_projection(device: str,
                        dtype: torch.dtype,
                        bias: bool = False) -> types.SimpleNamespace:
    model = types.SimpleNamespace(
        num_heads_tp=4,
        num_context_heads=4,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        qk_head_dim=24,
        v_head_dim=16,
        kv_lora_rank=32,
        kv_b_proj=torch.nn.Linear(32,
                                  128,
                                  bias=bias,
                                  dtype=dtype,
                                  device=device),
        apply_rotary_emb=True,
        out_scale=None,
    )
    model._use_kvbproj_strided_out = types.MethodType(
        mla_module.MLA._use_kvbproj_strided_out, model)
    model._get_kvbproj_head_weights = types.MethodType(
        mla_module.MLA._get_kvbproj_head_weights, model)
    model._project_context_kv_strided = types.MethodType(
        mla_module.MLA._project_context_kv_strided, model)
    model._project_context_kv = types.MethodType(
        mla_module.MLA._project_context_kv, model)
    return model


@pytest.mark.cpu_only
def test_kvb_weight_views_follow_weight_replacement() -> None:
    """Replacing projection weights must invalidate the cached per-head views."""
    model = _context_projection("cpu", torch.bfloat16)
    first_k, first_v = model._get_kvbproj_head_weights()
    cached_k, cached_v = model._get_kvbproj_head_weights()
    assert cached_k is first_k and cached_v is first_v
    model.kv_b_proj.weight = torch.nn.Parameter(
        torch.randn_like(model.kv_b_proj.weight))
    new_k, new_v = model._get_kvbproj_head_weights()
    assert new_k is not first_k and new_v is not first_v
    torch.testing.assert_close(new_k.flatten(0, 1), model.kv_b_proj.weight[:64])
    torch.testing.assert_close(new_v.flatten(0, 1), model.kv_b_proj.weight[64:])


@pytest.mark.parametrize(
    "device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
@pytest.mark.parametrize("num_tokens", [1, 17])
@pytest.mark.parametrize("case",
                         ["eligible", "architecture", "dtype", "shape", "bias"])
@pytest.mark.parametrize("apply_rope", [False, True])
def test_kvb_context_layout(monkeypatch, device, num_tokens, case,
                            apply_rope) -> None:
    """Check expansion parity, K/V strides, and dispatch for every eligibility gate."""
    torch.manual_seed(42)
    use_strided = case == "eligible"
    dtype = torch.float16 if case == "dtype" else torch.bfloat16
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(mla_module, "is_sm_100f",
                        lambda: case != "architecture")
    if device == "cpu":
        monkeypatch.setattr(torch.ops.trtllm, "bmm_out",
                            lambda a, b, out: out.copy_(torch.bmm(a, b)))
    monkeypatch.setattr(mla_module, "maybe_compiled_copy_",
                        lambda dst, src: dst.copy_(src))
    model = _context_projection(device, dtype, bias=case == "bias")
    if case == "shape":
        # Model a projection whose packed weight has the same numel but a
        # different shape; its own forward still produces the wide KV result.
        model.kv_b_proj.weight = torch.nn.Parameter(
            model.kv_b_proj.weight.flatten())
        monkeypatch.setattr(
            model.kv_b_proj,
            "forward",
            lambda x: torch.nn.functional.linear(
                x, model.kv_b_proj.weight.view(128, 32)),
        )
    assert model._use_kvbproj_strided_out() == use_strided
    model.apply_rotary_emb = apply_rope
    captured = {}

    def attention(q, k, v, metadata, forward_args):
        captured.update(k=k, v=v, latent=forward_args.latent_cache)
        return forward_args.output

    model.mha = types.SimpleNamespace(forward=attention)
    # Compressed KV is a slice of the latent cache and need not be contiguous.
    ckv = torch.randn(num_tokens, 40, dtype=dtype, device=device)[:, :32]
    q = torch.empty(num_tokens, 96, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, 8, dtype=dtype, device=device)
    output = torch.empty(num_tokens, 64, dtype=dtype, device=device)
    latent_cache = torch.empty(0, device=device)
    reference = model.kv_b_proj(ckv)
    projection = mock.Mock(wraps=model.kv_b_proj.forward)
    monkeypatch.setattr(model.kv_b_proj, "forward", projection)
    result = mla_module.MLA.forward_context_default(model, q, ckv, k_pe, None,
                                                    None, output, latent_cache)
    k = captured["k"].view(num_tokens, 4, 24)
    torch.testing.assert_close(k[..., :16].flatten(1),
                               reference[:, :64],
                               atol=0.0625,
                               rtol=0.01)
    torch.testing.assert_close(captured["v"],
                               reference[:, 64:],
                               atol=0.0625,
                               rtol=0.01)
    if apply_rope:
        torch.testing.assert_close(k[..., 16:], k_pe[:,
                                                     None, :].expand(-1, 4, -1))
    # Eligible projections own only V; fallback projections retain the joint KV storage.
    assert captured["k"].stride() == (96, 1)
    assert k[..., :16].transpose(0, 1).stride() == (24, 96, 1)
    v_stride = 64 if use_strided else 128
    assert captured["v"].stride() == (v_stride, 1)
    assert captured["v"].untyped_storage().nbytes() == num_tokens * v_stride * 2
    # Unflatten may normalize the stride of a singleton token dimension.
    v_out_token_stride = 64 if num_tokens == 1 else v_stride
    v_out = captured["v"].unflatten(-1, (4, 16)).transpose(0, 1)
    assert v_out.stride() == (16, v_out_token_stride, 1)
    assert captured["latent"] is latent_cache
    assert result is output
    assert projection.call_count == (0 if use_strided else 1)
