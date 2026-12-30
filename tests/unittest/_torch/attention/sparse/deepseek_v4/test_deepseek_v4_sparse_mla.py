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

"""
Tests for DeepSeek-V4 sparse MLA attention.
"""

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
    PrimsTSSparseMlaFmha,
    get_prims_ts_toolchain_unsupported_reason,
)
from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType,
    MLAParams,
    PositionalEmbeddingParams,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import (
    DeepseekV4AttentionType,
    DeepseekV4CacheManager,
    DeepseekV4TrtllmAttention,
    DeepseekV4TrtllmAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.indexer import DeepseekV4Indexer
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepSeekV4Params
from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
from tensorrt_llm._torch.attention.mla import MLA
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.functional import PositionEmbeddingType, RopeEmbeddingUtils
from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping


@pytest.fixture(autouse=True)
def _strict_precompile_workers(monkeypatch):
    """A PrimTS precompile worker failure is an error here, not a logged fallback."""
    monkeypatch.setenv("TLLM_PRIMTS_WARM_STRICT", "1")


@dataclass(kw_only=True, frozen=True)
class Scenario:
    dtype: torch.dtype = torch.bfloat16
    kv_cache_dtype: torch.dtype = torch.bfloat16
    num_layers: int = 3
    num_heads: int = 128
    num_kv_heads: int = 1
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512  # raw config value; effective = 448 when rope_append=False
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 512
    rope_append: bool = False  # DeepSeek-V4 requires rope_append=False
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
    kv_cache_tokens_per_block: int = 128
    window_size: int = 128
    compress_ratios: List[int] = field(default_factory=lambda: [1, 4, 128])
    index_topk: int = 512


@dataclass(kw_only=True, frozen=True)
class RopeConfig:
    hidden_size: int = 7168
    num_attention_heads: int = 128
    rope_scaling: dict = field(
        default_factory=lambda: {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "type": "yarn",
        }
    )
    max_position_embeddings: int = 163840
    rope_theta: float = 10000.0
    qk_rope_head_dim: int = 64
    model_type: str = "deepseek_v3"


# Layers to test: layer 0 → compress_ratio=1, layer 1 → ratio=4, layer 2 → ratio=128
TEST_LAYERS = [0, 1, 2]

# The widest generation window the parameterized test exercises, i.e. the static
# ceiling the DSA metadata sizes its expanded buffers from. Matches
# DeepSeek-V4-Pro-DSpark's max_draft_len=5 -> next_n=6.
MAX_GENERATION_SEQ_LEN_Q = 6


# RoPE helpers
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rotate_k_pe_for_ctx(
    k_pe: torch.Tensor, rope_cos_sin: torch.Tensor, sequence_lengths: List[int]
) -> torch.Tensor:
    k_pe_ref_list = []
    total_tokens = 0
    for seq_len in sequence_lengths:
        k_pe_seq = k_pe[total_tokens : total_tokens + seq_len].unsqueeze(-2)
        cos, sin = rope_cos_sin[:seq_len].chunk(2, dim=-2)
        k_pe_seq = k_pe_seq.unflatten(-1, [-1, 2]).transpose(-2, -1).flatten(start_dim=-2)
        k_pe_seq = ((k_pe_seq * cos) + (rotate_half(k_pe_seq) * sin)).to(dtype=k_pe_seq.dtype)
        k_pe_seq = k_pe_seq.unflatten(-1, [2, -1]).transpose(-2, -1).flatten(start_dim=-2)
        k_pe_ref_list.append(k_pe_seq)
        total_tokens += seq_len
    return torch.cat(k_pe_ref_list).squeeze(-2)


def _rotate_fused_q_for_ctx(
    fused_q: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    sequence_lengths: List[int],
    num_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> torch.Tensor:
    fused_q = fused_q.clone()
    fused_head_dim = kv_lora_rank + qk_rope_head_dim
    total_tokens = 0
    for seq_len in sequence_lengths:
        fused_q_seq = fused_q[total_tokens : total_tokens + seq_len].view(
            seq_len, num_heads, fused_head_dim
        )
        q_rope = fused_q_seq[..., -qk_rope_head_dim:]
        cos, sin = rope_cos_sin[:seq_len].chunk(2, dim=-2)
        q_rope = q_rope.unflatten(-1, [-1, 2]).transpose(-2, -1).flatten(start_dim=-2)
        q_rope = ((q_rope * cos) + (rotate_half(q_rope) * sin)).to(dtype=fused_q.dtype)
        q_rope = q_rope.unflatten(-1, [2, -1]).transpose(-2, -1).flatten(start_dim=-2)
        fused_q_seq[..., -qk_rope_head_dim:] = q_rope
        fused_q[total_tokens : total_tokens + seq_len] = fused_q_seq.view(seq_len, -1)
        total_tokens += seq_len
    return fused_q


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _create_cache_manager(scenario: Scenario, context_lengths: List[int], max_seq_len: int):
    sparse_config = DeepSeekV4SparseAttentionConfig(
        index_n_heads=64,
        index_head_dim=128,
        window_size=scenario.window_size,
        compress_ratios=scenario.compress_ratios,
        index_topk=scenario.index_topk,
        skip_indexer_for_short_seqs=False,
    )
    batch_size = len(context_lengths)
    max_input_len = max(context_lengths)

    cache_manager = DeepseekV4CacheManager(
        kv_cache_config=KvCacheConfig(
            max_tokens=max_seq_len * batch_size,
            enable_block_reuse=False,
            event_buffer_max_size=0,
        ),
        kv_cache_type=CacheTypeCpp.SELFKONLY,
        num_layers=scenario.num_layers,
        num_kv_heads=1,
        # When rope_append=False: effective kv_lora_rank is 448, head_dim = 448 + 64 = 512
        head_dim=(
            scenario.kv_lora_rank - scenario.qk_rope_head_dim
            if not scenario.rope_append
            else scenario.kv_lora_rank
        )
        + scenario.qk_rope_head_dim,
        tokens_per_block=scenario.kv_cache_tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=batch_size,
        max_input_len=max_input_len,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.BF16,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=max_input_len * batch_size + batch_size,
        sparse_attn_config=sparse_config,
    )
    return cache_manager, sparse_config


def _prefill_compress_buffer(
    cache_manager: DeepseekV4CacheManager,
    layer_idx: int,
    context_lengths: List[int],
    request_ids: List[int],
    head_dim: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Pre-fill COMPRESS buffer with known random data.

    Returns flat reference data per request.
    """
    compress_ratio = cache_manager._compress_ratios[layer_idx]
    buffer = cache_manager.get_buffers(layer_idx, DeepseekV4AttentionType.COMPRESS)
    tokens_per_block_compressed = cache_manager.compressed_block_sizes[layer_idx]

    ref_data = []
    for req_idx, ctx_len in enumerate(context_lengths):
        num_compressed = ctx_len // compress_ratio
        data = torch.randn(num_compressed, head_dim, device=device, dtype=torch.bfloat16)
        ref_data.append(data)

        block_ids = cache_manager.get_cache_indices(
            request_ids[req_idx], layer_idx, DeepseekV4AttentionType.COMPRESS
        )
        for tok_idx in range(num_compressed):
            block_idx = tok_idx // tokens_per_block_compressed
            offset = tok_idx % tokens_per_block_compressed
            buffer[block_ids[block_idx], offset, :head_dim] = data[tok_idx]

    return ref_data


def _grow_compress_buffer_for_generation(
    cache_manager: DeepseekV4CacheManager,
    layer_idx: int,
    request_ids: List[int],
    head_dim: int,
    device: torch.device,
    kv_lens: List[int],
    compress_ref_data_per_layer: List[torch.Tensor],
):
    """Grow COMPRESS buffer and ref data for generation steps.

    As KV length increases during generation, new compressed tokens appear.
    This appends random data for those new entries to both the COMPRESS buffer
    and the reference data list (in-place).
    """
    compress_ratio = cache_manager._compress_ratios[layer_idx]
    buffer = cache_manager.get_buffers(layer_idx, DeepseekV4AttentionType.COMPRESS)
    tokens_per_block_compressed = cache_manager.tokens_per_block // compress_ratio

    for req_idx in range(len(request_ids)):
        old_count = compress_ref_data_per_layer[req_idx].shape[0]
        new_total = kv_lens[req_idx] // compress_ratio
        num_new = new_total - old_count
        if num_new <= 0:
            continue
        new_data = torch.randn(num_new, head_dim, device=device, dtype=torch.bfloat16)
        block_ids = cache_manager.get_cache_indices(
            request_ids[req_idx], layer_idx, DeepseekV4AttentionType.COMPRESS
        )
        for j in range(num_new):
            tok_idx = old_count + j
            block_idx = tok_idx // tokens_per_block_compressed
            offset = tok_idx % tokens_per_block_compressed
            buffer[block_ids[block_idx], offset, :head_dim] = new_data[j]
        compress_ref_data_per_layer[req_idx] = torch.cat(
            [compress_ref_data_per_layer[req_idx], new_data], dim=0
        )


def _build_compressed_topk_indices(
    token_positions: List[int],
    compress_ratio: int,
    topk: int,
    device: torch.device,
) -> torch.Tensor:
    """Build random topk indices into compressed space for testing."""
    num_tokens = len(token_positions)
    indices = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=device)
    for i, pos in enumerate(token_positions):
        num_compressed = (pos + 1) // compress_ratio
        if num_compressed > 0:
            valid_k = min(topk, num_compressed)
            selected = torch.randperm(num_compressed, device=device)[:valid_k].sort().values
            indices[i, :valid_k] = selected.to(torch.int32)
    return indices


def _softmax_with_sink(
    logits: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Numerically stable softmax with an optional per-head sink in the denominator.

    The sink behaves like a virtual register key whose value is zero: it
    contributes exp(sink - max) to the denominator only, leaving the numerator
    untouched.
    """
    fp32_logits = logits.float()
    if attn_sink is None:
        return torch.softmax(fp32_logits, dim=-1).to(out_dtype)
    max_val = fp32_logits.amax(dim=-1, keepdim=True)
    num = torch.exp(fp32_logits - max_val)
    denom = num.sum(dim=-1, keepdim=True)
    sink = attn_sink.float().view(-1, 1, 1)
    denom = denom + torch.exp(sink - max_val)
    return (num / denom).to(out_dtype)


def calculate_deepseek_v4_ref_ctx_sparse(
    fused_q_rot: torch.Tensor,
    latent_cache_ref: torch.Tensor,
    compressed_ref_data: Optional[List[torch.Tensor]],
    swa_window_size: int,
    compressed_topk_indices: Optional[torch.Tensor],
    seq_lens: List[int],
    num_heads: int,
    kv_lora_rank: int,
    v_head_dim: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    q_scaling: float,
    compress_ratio: int,
    attn_sink: Optional[torch.Tensor] = None,
):
    """Per-token reference attention for DeepSeek-V4 context phase.

    For compress_ratio==1: only SWA tokens (causal window).
    For compress_ratio==4: SWA tokens + indexer topk compressed tokens.
    For compress_ratio==128: SWA tokens + all compressed tokens.
    """
    fused_head_dim = kv_lora_rank + qk_rope_head_dim
    bmm1_scale = 1 / (math.sqrt(qk_nope_head_dim + qk_rope_head_dim) * q_scaling)

    ref_results = []
    token_offset = 0
    for batch_idx, seq_len in enumerate(seq_lens):
        per_token_outputs = []
        for token_idx in range(seq_len):
            global_token_idx = token_offset + token_idx
            pos = token_idx

            # Gather SWA KV
            swa_start = max(0, pos - swa_window_size + 1)
            swa_end = pos + 1
            swa_kv = latent_cache_ref[token_offset + swa_start : token_offset + swa_end]

            # Gather compressed KV
            if compress_ratio > 1 and compressed_ref_data is not None:
                if compress_ratio == 4 and compressed_topk_indices is not None:
                    indices_row = compressed_topk_indices[global_token_idx]
                    valid = indices_row[indices_row >= 0]
                    comp_kv = compressed_ref_data[batch_idx][valid.long()]
                elif compress_ratio == 128:
                    num_comp = (pos + 1) // compress_ratio
                    comp_kv = compressed_ref_data[batch_idx][:num_comp]
                else:
                    comp_kv = torch.empty(
                        0,
                        swa_kv.shape[-1],
                        device=swa_kv.device,
                        dtype=swa_kv.dtype,
                    )

                if comp_kv.numel() > 0:
                    all_kv = torch.cat([swa_kv, comp_kv], dim=0)
                else:
                    all_kv = swa_kv
            else:
                all_kv = swa_kv

            # Compute attention
            q_tok = fused_q_rot[global_token_idx].view(num_heads, fused_head_dim)
            k_sel = all_kv.unsqueeze(0).expand(num_heads, -1, -1)
            v_sel = all_kv[:, :v_head_dim].unsqueeze(0).expand(num_heads, -1, -1)

            attn_w = torch.matmul(q_tok.unsqueeze(1), k_sel.transpose(1, 2)) * bmm1_scale
            attn_w = _softmax_with_sink(attn_w, attn_sink, fused_q_rot.dtype)
            out = torch.matmul(attn_w, v_sel).squeeze(1)
            per_token_outputs.append(out.reshape(1, num_heads * v_head_dim))

        ref_results.append(torch.cat(per_token_outputs, dim=0))
        token_offset += seq_len

    return torch.cat(ref_results, dim=0)


def _seq_lens_q_or_uniform(
    num_query_tokens: int, num_requests: int, seq_lens_q: Optional[List[int]]
) -> List[int]:
    """Per-request query-token counts, defaulting to the uniform split.

    The reference implementations below used to derive this as
    ``num_query_tokens // num_requests``. That is the assumption under test once
    a scheduler can hand each request its own verify window, so it is a
    parameter now; passing None keeps the historical behavior for callers whose
    batches really are uniform.
    """
    if seq_lens_q is not None:
        assert len(seq_lens_q) == num_requests, (
            f"got {len(seq_lens_q)} query lengths for {num_requests} requests"
        )
        assert sum(seq_lens_q) == num_query_tokens, (
            f"query lengths sum to {sum(seq_lens_q)} but {num_query_tokens} "
            f"query tokens were supplied"
        )
        return [int(v) for v in seq_lens_q]
    assert num_query_tokens % num_requests == 0, (
        f"{num_query_tokens} query tokens do not split evenly across "
        f"{num_requests} requests; pass seq_lens_q explicitly"
    )
    return [num_query_tokens // num_requests] * num_requests


def _rotate_gen_inputs(
    fused_q: torch.Tensor,
    q_pe: torch.Tensor,
    compressed_kv: torch.Tensor,
    k_pe: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    seq_lens_kv: List[int],
    num_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    seq_lens_q: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    fused_head_dim = kv_lora_rank + qk_rope_head_dim
    num_requests = len(seq_lens_kv)
    q_lens = _seq_lens_q_or_uniform(fused_q.shape[0], num_requests, seq_lens_q)
    q_starts = [0]
    for q_len in q_lens:
        q_starts.append(q_starts[-1] + q_len)

    fused_q_rot = fused_q.clone()
    new_latent_list = []

    for i in range(num_requests):
        past_len = seq_lens_kv[i]
        seq_len_q = q_lens[i]
        lo, hi = q_starts[i], q_starts[i + 1]

        fused_q_seq = fused_q_rot[lo:hi].unflatten(-1, [num_heads, fused_head_dim])
        q_pe_seq = q_pe[lo:hi]
        compressed_kv_seq = compressed_kv[lo:hi]
        k_pe_seq = k_pe[lo:hi].unsqueeze(-2)

        cos, sin = rope_cos_sin[past_len : past_len + seq_len_q].chunk(2, dim=-2)

        # Apply RoPE to q_pe
        q_pe_seq = q_pe_seq.unflatten(-1, [-1, 2]).transpose(-2, -1).flatten(start_dim=-2)
        q_pe_seq = ((q_pe_seq * cos) + (rotate_half(q_pe_seq) * sin)).to(dtype=q_pe_seq.dtype)
        q_pe_seq = q_pe_seq.unflatten(-1, [2, -1]).transpose(-2, -1).flatten(start_dim=-2)
        fused_q_seq[..., -qk_rope_head_dim:] = q_pe_seq

        # Apply RoPE to k_pe
        k_pe_seq = k_pe_seq.unflatten(-1, [-1, 2]).transpose(-2, -1).flatten(start_dim=-2)
        k_pe_seq = ((k_pe_seq * cos) + (rotate_half(k_pe_seq) * sin)).to(dtype=k_pe_seq.dtype)
        k_pe_seq = k_pe_seq.unflatten(-1, [2, -1]).transpose(-2, -1).flatten(start_dim=-2)

        # Build new-token latent: [compressed_kv, rotated_k_pe]
        new_latent = torch.cat([compressed_kv_seq.unsqueeze(-2), k_pe_seq], dim=-1).squeeze(
            -2
        )  # [seq_len_q, head_dim]
        new_latent_list.append(new_latent)

    return fused_q_rot, torch.cat(new_latent_list, dim=0)


def calculate_deepseek_v4_ref_gen_sparse(
    fused_q_rot: torch.Tensor,
    new_latent_cache: torch.Tensor,
    latent_cache_ref: torch.Tensor,
    compressed_ref_data: Optional[List[torch.Tensor]],
    compressed_topk_indices: Optional[torch.Tensor],
    swa_window_size: int,
    seq_lens_kv: List[int],
    num_heads: int,
    kv_lora_rank: int,
    v_head_dim: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    q_scaling: float,
    compress_ratio: int,
    attn_sink: Optional[torch.Tensor] = None,
    seq_lens_q: Optional[List[int]] = None,
    return_lse: bool = False,
):
    """Reference attention for DeepSeek-V4 generation phase.

    With return_lse, also returns the per-token, per-head log-sum-exp of the logits and the sink.
    """
    fused_head_dim = kv_lora_rank + qk_rope_head_dim
    bmm1_scale = 1 / (math.sqrt(qk_nope_head_dim + qk_rope_head_dim) * q_scaling)
    num_requests = len(seq_lens_kv)
    q_lens = _seq_lens_q_or_uniform(fused_q_rot.shape[0], num_requests, seq_lens_q)
    q_starts = [0]
    for q_len in q_lens:
        q_starts.append(q_starts[-1] + q_len)

    ref_results = []
    lse_results = []
    latent_cache_list = []
    total_past_tokens = 0
    for i in range(num_requests):
        past_len = seq_lens_kv[i]
        seq_len_q = q_lens[i]
        lo, hi = q_starts[i], q_starts[i + 1]

        fused_q_seq = fused_q_rot[lo:hi].unflatten(-1, [num_heads, fused_head_dim])

        # New token's latent cache
        new_token_latent = new_latent_cache[lo:hi].unsqueeze(-2)  # [seq_len_q, 1, head_dim]

        # Past latent cache
        past_latent = latent_cache_ref[total_past_tokens : total_past_tokens + past_len].unsqueeze(
            -2
        )

        # Combine past + new
        full_latent = torch.cat([past_latent, new_token_latent], dim=0)
        latent_cache_list.append(full_latent)

        # For each query token, gather the relevant KV
        for qi in range(seq_len_q):
            q_tok = fused_q_seq[qi]  # [num_heads, fused_head_dim]
            current_kv_len = past_len + qi + 1
            current_pos = past_len + qi

            # SWA window
            swa_start = max(0, current_pos - swa_window_size + 1)
            swa_end = current_pos + 1
            swa_kv = full_latent[swa_start:swa_end].squeeze(-2)

            # Compressed KV
            if compress_ratio > 1 and compressed_ref_data is not None:
                if compress_ratio == 4 and compressed_topk_indices is not None:
                    row = lo + qi
                    indices_row = compressed_topk_indices[row]
                    valid = indices_row[indices_row >= 0]
                    comp_kv = compressed_ref_data[i][valid.long()]
                elif compress_ratio == 128:
                    num_comp = current_kv_len // compress_ratio
                    comp_kv = compressed_ref_data[i][:num_comp]
                else:
                    comp_kv = torch.empty(
                        0,
                        swa_kv.shape[-1],
                        device=swa_kv.device,
                        dtype=swa_kv.dtype,
                    )

                if comp_kv.numel() > 0:
                    all_kv = torch.cat([swa_kv, comp_kv], dim=0)
                else:
                    all_kv = swa_kv
            else:
                all_kv = swa_kv

            k_sel = all_kv.unsqueeze(0).expand(num_heads, -1, -1)
            v_sel = all_kv[:, :v_head_dim].unsqueeze(0).expand(num_heads, -1, -1)

            attn_w = torch.matmul(q_tok.unsqueeze(1), k_sel.transpose(1, 2)) * bmm1_scale
            if return_lse:
                logits = (q_tok.float() @ all_kv.float().transpose(0, 1)) * bmm1_scale
                if attn_sink is not None:
                    logits = torch.cat([logits, attn_sink.float().view(-1, 1)], dim=-1)
                lse_results.append(torch.logsumexp(logits, dim=-1))
            attn_w = _softmax_with_sink(attn_w, attn_sink, fused_q_rot.dtype)
            out = torch.matmul(attn_w, v_sel).squeeze(1)
            ref_results.append(out.reshape(1, num_heads * v_head_dim))

        total_past_tokens += past_len

    ref_result = torch.cat(ref_results, dim=0)
    new_latent_cache_out = torch.cat(latent_cache_list).squeeze(-2)
    if return_lse:
        return ref_result, new_latent_cache_out, torch.stack(lse_results)
    return ref_result, new_latent_cache_out


def _allocate_kv_cache_for_generation(
    cache_manager, requests: List[LlmRequest], num_new_tokens: int = 1
):
    """Extend each request's KV allocation by ``num_new_tokens``.

    One call covers one token. A speculative step appends `1 + draft_len` of
    them, and the shortfall only bites once a request crosses a page boundary --
    at which point the block table has no entry for the new block and the read
    is an illegal access rather than a clean failure.
    """
    for _ in range(num_new_tokens):
        for req in requests:
            assert cache_manager.try_allocate_generation(req), (
                f"Failed to allocate generation KV cache for request {req.py_request_id}"
            )


def _create_rope_config(scenario: Scenario) -> RopeConfig:
    return RopeConfig(
        hidden_size=scenario.hidden_size,
        num_attention_heads=scenario.num_heads,
        rope_scaling={
            "beta_fast": scenario.rope_beta_fast,
            "beta_slow": scenario.rope_beta_slow,
            "factor": scenario.rope_factor,
            "mscale": scenario.rope_mscale,
            "mscale_all_dim": scenario.rope_mscale_all_dim,
            "original_max_position_embeddings": scenario.rope_original_max_position_embeddings,
            "type": scenario.rope_type,
        },
        max_position_embeddings=scenario.max_position_embeddings,
        rope_theta=scenario.rope_theta,
        qk_rope_head_dim=scenario.qk_rope_head_dim,
        model_type=scenario.model_type,
    )


def _create_rope_cos_sin(scenario: Scenario, device: torch.device) -> torch.Tensor:
    rope_config = _create_rope_config(scenario)
    return (
        torch.tensor(
            RopeEmbeddingUtils.create_sinusoidal_positions_yarn(
                rope_config.max_position_embeddings,
                rope_config.qk_rope_head_dim,
                rope_config.rope_theta,
                rope_config.rope_scaling["factor"],
                rope_config.rope_scaling["original_max_position_embeddings"],
                rope_config.rope_scaling["beta_fast"],
                rope_config.rope_scaling["beta_slow"],
                rope_config.rope_scaling["mscale"],
                rope_config.rope_scaling["mscale_all_dim"],
            )[1],
            dtype=torch.float32,
            device=device,
        )
        .reshape(rope_config.max_position_embeddings, -1, 2)
        .transpose(-2, -1)
    )


def _create_pos_embd_params(scenario: Scenario) -> PositionalEmbeddingParams:
    return PositionalEmbeddingParams(
        type=PositionEmbeddingType.yarn,
        rope=RopeParams.from_config(_create_rope_config(scenario)),
        is_neox=False,
    )


@skip_pre_blackwell
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_deepseek_v4_indexer_decode_start_event(monkeypatch, phase: str):
    """Forward the real CUDA event to decode selection without delaying logits or prefill."""
    scenario = Scenario(hidden_size=128, q_lora_rank=32, max_position_embeddings=4096)
    context_lengths = [2048]
    cache_manager, sparse_config = _create_cache_manager(scenario, context_lengths, 4096)

    class DecodeStartEvent(torch.cuda.Event):
        def __init__(self):
            super().__init__()
            self.was_waited = False

        def wait(self, stream=None):
            self.was_waited = True
            return super().wait(stream)

    try:
        request = LlmRequest(
            request_id=0,
            max_new_tokens=2,
            input_tokens=list(range(context_lengths[0])),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        scheduled_batch = ScheduledRequests()
        scheduled_batch.append_context_request(request)
        cache_manager.prepare_context(request)
        cache_manager.resize_context(request, request.context_chunk_size)
        indexer = DeepseekV4Indexer(
            quant_config=None,
            pos_embd_params=_create_pos_embd_params(scenario),
            mla_params=MLAParams(
                q_lora_rank=scenario.q_lora_rank,
                qk_rope_head_dim=scenario.qk_rope_head_dim,
                hidden_size=scenario.hidden_size,
            ),
            skip_create_weights_in_init=False,
            sparse_params=DeepSeekV4Params(
                index_n_heads=64,
                index_head_dim=128,
                index_topk=scenario.index_topk,
                indexer_k_dtype=sparse_config.indexer_k_dtype,
                compress_ratios=scenario.compress_ratios,
                skip_indexer_for_short_seqs=False,
                use_cute_dsl_paged_mqa_logits=False,
            ),
            dtype=scenario.dtype,
            compress_ratio=4,
            layer_idx=1,
        ).cuda()
        with torch.no_grad():
            for parameter in indexer.parameters():
                parameter.zero_()

        metadata = DeepseekV4TrtllmAttentionMetadata(
            seq_lens=torch.tensor(context_lengths, dtype=torch.int32),
            request_ids=[0],
            max_num_requests=1,
            num_contexts=1,
            prompt_lens=context_lengths,
            max_num_tokens=context_lengths[0],
            kv_cache_manager=cache_manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            sparse_attention_config=sparse_config,
        )
        metadata.prepare()
        qr = torch.zeros(
            (context_lengths[0], scenario.q_lora_rank), dtype=scenario.dtype, device="cuda"
        )
        hidden_states = torch.zeros(
            (context_lengths[0], scenario.hidden_size), dtype=scenario.dtype, device="cuda"
        )
        position_ids = torch.arange(context_lengths[0], dtype=torch.int32, device="cuda")
        with torch.no_grad():
            indexer(qr, hidden_states, metadata, position_ids)

        if phase == "decode":
            request.context_current_position = context_lengths[0]
            request.add_new_token(context_lengths[0], 0)
            cache_manager.update_context_resources(scheduled_batch)
            _allocate_kv_cache_for_generation(cache_manager, [request], num_new_tokens=1)
            metadata = DeepseekV4TrtllmAttentionMetadata(
                seq_lens=torch.tensor([1], dtype=torch.int32),
                request_ids=[0],
                max_num_requests=1,
                num_contexts=0,
                prompt_lens=context_lengths,
                max_num_tokens=1,
                kv_cache_manager=cache_manager,
                kv_cache_params=KVCacheParams(
                    use_cache=True, num_cached_tokens_per_seq=context_lengths
                ),
                mapping=Mapping(world_size=1, rank=0, tp_size=1),
                sparse_attention_config=sparse_config,
            )
            metadata.prepare()
            qr = qr[:1]
            hidden_states = hidden_states[:1]
            position_ids = torch.tensor(context_lengths, dtype=torch.int32, device="cuda")

        event = DecodeStartEvent()
        event.record()
        selection_phases = set()
        original_topk = indexer.top_k.forward
        original_decode_logits = indexer._call_paged_mqa_logits

        def observed_decode_logits(*args, **kwargs):
            assert not event.was_waited, "Q completion must not delay indexer logits"
            return original_decode_logits(*args, **kwargs)

        def observed_topk(*args, **kwargs):
            is_prefill = kwargs["is_prefill"]
            assert event.was_waited == (not is_prefill)
            selection_phases.add(is_prefill)
            return original_topk(*args, **kwargs)

        monkeypatch.setattr(indexer, "_call_paged_mqa_logits", observed_decode_logits)
        monkeypatch.setattr(indexer.top_k, "forward", observed_topk)
        with torch.no_grad():
            result = indexer(
                qr, hidden_states, metadata, position_ids, decode_topk_start_event=event
            )
        torch.cuda.synchronize()

        assert selection_phases == {phase == "prefill"}
        assert event.was_waited == (phase == "decode")
        assert result.shape == (hidden_states.shape[0], scenario.index_topk)
        assert (result >= 0).any()
    finally:
        cache_manager.shutdown()


@skip_pre_blackwell
def test_deepseek_v4_module_decode_start_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enqueue Q and its completion record before dispatching the overlapping indexer."""
    monkeypatch.setenv("TRTLLM_MLA_EXTRA_OVERLAP", "1")
    monkeypatch.setenv("TRTLLM_MLA_Q_B_PROJ_USE_CUTE_DSL", "0")
    scenario = Scenario(
        hidden_size=128,
        num_heads=16,
        q_lora_rank=64,
        qk_nope_head_dim=448,
        max_position_embeddings=4096,
    )
    context_lengths = [2048]
    cache_manager, sparse_config = _create_cache_manager(scenario, context_lengths, 4096)
    try:
        mapping = Mapping(world_size=1, rank=0, tp_size=1)
        mla = MLA(
            hidden_size=scenario.hidden_size,
            num_attention_heads=scenario.num_heads,
            num_key_value_heads=scenario.num_kv_heads,
            qk_nope_head_dim=scenario.qk_nope_head_dim,
            qk_rope_head_dim=scenario.qk_rope_head_dim,
            v_head_dim=scenario.v_head_dim,
            q_lora_rank=scenario.q_lora_rank,
            kv_lora_rank=scenario.kv_lora_rank - scenario.qk_rope_head_dim,
            predicted_tokens_per_seq=1,
            max_position_embeddings=scenario.max_position_embeddings,
            bias=False,
            aux_stream_dict={
                role: torch.cuda.Stream()
                for role in (
                    AuxStreamType.Attention,
                    AuxStreamType.MlaCompressor,
                    AuxStreamType.MlaIndexer,
                    AuxStreamType.MlaIndexerAux,
                )
            },
            pos_embd_params=_create_pos_embd_params(scenario),
            layer_idx=1,
            dtype=scenario.dtype,
            config=ModelConfig(mapping=mapping, sparse_attention_config=sparse_config),
            num_groups=1,
            o_lora_rank=128,
        ).cuda()
        with torch.no_grad():
            for parameter in mla.parameters():
                parameter.zero_()

        request = LlmRequest(
            request_id=0,
            max_new_tokens=2,
            input_tokens=list(range(context_lengths[0])),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        scheduled_batch = ScheduledRequests()
        scheduled_batch.append_context_request(request)
        cache_manager.prepare_context(request)
        cache_manager.resize_context(request, request.context_chunk_size)
        metadata = DeepseekV4TrtllmAttentionMetadata(
            seq_lens=torch.tensor(context_lengths, dtype=torch.int32),
            request_ids=[0],
            max_num_requests=1,
            num_contexts=1,
            prompt_lens=context_lengths,
            max_num_tokens=context_lengths[0],
            kv_cache_manager=cache_manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            mapping=mapping,
            sparse_attention_config=sparse_config,
        )
        metadata.prepare()
        hidden_states = torch.zeros(
            (context_lengths[0], scenario.hidden_size), dtype=scenario.dtype, device="cuda"
        )
        position_ids = torch.arange(context_lengths[0], dtype=torch.int32, device="cuda")
        output = torch.empty(
            (context_lengths[0], scenario.num_heads * scenario.v_head_dim),
            dtype=scenario.dtype,
            device="cuda",
        )
        with torch.no_grad():
            mla.forward_impl(position_ids, hidden_states, metadata, [output])

        request.context_current_position = context_lengths[0]
        request.add_new_token(context_lengths[0], 0)
        cache_manager.update_context_resources(scheduled_batch)
        _allocate_kv_cache_for_generation(cache_manager, [request], num_new_tokens=1)
        metadata = DeepseekV4TrtllmAttentionMetadata(
            seq_lens=torch.tensor([1], dtype=torch.int32),
            request_ids=[0],
            max_num_requests=1,
            num_contexts=0,
            prompt_lens=context_lengths,
            max_num_tokens=1,
            kv_cache_manager=cache_manager,
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=context_lengths
            ),
            mapping=mapping,
            sparse_attention_config=sparse_config,
        )
        metadata.prepare()
        hidden_states = hidden_states[:1]
        position_ids = torch.tensor(context_lengths, dtype=torch.int32, device="cuda")
        output = output[:1]
        q_projected = False
        indexer_entered = False

        class QCompletionEvent(torch.cuda.Event):
            def __init__(self) -> None:
                super().__init__()
                self.was_recorded = False

            def record(self, stream: torch.cuda.Stream | None = None) -> None:
                assert q_projected, "Q must be enqueued before its completion record"
                result = super().record(stream)
                self.was_recorded = True
                return result

        producer = QCompletionEvent()
        original_q_projection = mla.q_b_proj.forward
        original_indexer = mla.indexer.forward

        def observed_q_projection(*args, **kwargs) -> torch.Tensor:
            nonlocal q_projected
            result = original_q_projection(*args, **kwargs)
            q_projected = True
            return result

        def observed_indexer(*args, **kwargs) -> torch.Tensor:
            nonlocal indexer_entered
            assert q_projected, "Q must be enqueued before indexer entry"
            assert producer.was_recorded, "Q completion must be recorded before indexer entry"
            assert kwargs.get("decode_topk_start_event") is producer, (
                "The indexer must receive the same Q completion event"
            )
            indexer_entered = True
            return original_indexer(*args, **kwargs)

        monkeypatch.setattr(mla, "dsv4_compressor_event", producer)
        monkeypatch.setattr(mla.q_b_proj, "forward", observed_q_projection)
        monkeypatch.setattr(mla.indexer, "forward", observed_indexer)
        with torch.no_grad(), with_multi_stream(True):
            mla.forward_impl(position_ids, hidden_states, metadata, [output])
        torch.cuda.synchronize()

        assert indexer_entered, "The decode forward must exercise indexer overlap"
        assert torch.isfinite(output).all()
    finally:
        torch.cuda.synchronize()
        cache_manager.shutdown()


@skip_pre_blackwell
# 16 local heads is the TP=4 Flash shape. With a single one-token request the
# dynamic sparse SwapsMmaAb autotuner halves the Q tile when it can, so 8, 16 and
# 32 heads run the Q8 (full and half tile) and Q16 kernels.
@pytest.mark.parametrize("local_num_heads", [8, 16, 32])
def test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro(local_num_heads: int):
    """Reproduce the tp=4 Flash warmup sparse-MLA kernel shape.

    The full DeepSeek-V4 model has 64 effective Q heads when rope_append=False.
    With TP=4, each rank launches the sparse MLA kernel with 16 local Q heads.
    This single-rank test uses that local head count, plus 8 and 32 heads, to
    cover the attention kernel argument shape without involving TP collectives.
    """
    scenario = Scenario()
    device = torch.device("cuda")
    dtype = scenario.dtype
    torch.manual_seed(42)

    context_lengths = [1]
    layer_idx = 0
    ratio = scenario.compress_ratios[layer_idx]
    assert ratio == 1

    qk_nope_head_dim = scenario.qk_nope_head_dim
    qk_rope_head_dim = scenario.qk_rope_head_dim
    v_head_dim = scenario.v_head_dim
    rope_append = scenario.rope_append
    kv_lora_rank = (
        scenario.kv_lora_rank - qk_rope_head_dim if not rope_append else scenario.kv_lora_rank
    )
    head_dim = kv_lora_rank + qk_rope_head_dim

    cache_manager, sparse_config = _create_cache_manager(scenario, context_lengths, max_seq_len=1)
    request = LlmRequest(
        request_id=0,
        max_new_tokens=1,
        input_tokens=[0],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    cache_manager.prepare_context(request)
    cache_manager.resize_context(request, request.context_chunk_size)

    pos_embd_params = _create_pos_embd_params(scenario)
    mla_params = MLAParams(
        q_lora_rank=scenario.q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        rope_append=rope_append,
        predicted_tokens_per_seq=1,
        hidden_size=scenario.hidden_size,
    )
    q_scaling = 1.0 / (scenario.rope_mscale * scenario.rope_mscale)

    layer = DeepseekV4TrtllmAttention(
        layer_idx=layer_idx,
        num_heads=local_num_heads,
        head_dim=head_dim,
        num_kv_heads=1,
        q_scaling=q_scaling,
        pos_embd_params=pos_embd_params,
        mla_params=mla_params,
        sparse_attention_config=sparse_config,
        skip_create_weights_in_init=True,
    )
    layer.update_quant_config(None)
    attn_sink = torch.randn(local_num_heads, dtype=torch.float32, device=device).mul_(0.5)
    setattr(layer, "attn_sink", torch.nn.Parameter(attn_sink, requires_grad=False))

    attn_metadata = DeepseekV4TrtllmAttentionMetadata(
        seq_lens=torch.tensor(context_lengths, dtype=torch.int),
        request_ids=[0],
        max_num_requests=1,
        num_contexts=1,
        prompt_lens=context_lengths,
        max_num_tokens=1,
        kv_cache_manager=cache_manager,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        sparse_attention_config=sparse_config,
    )
    attn_metadata.prepare()

    assert attn_metadata.sparse_mla_topk_lens[ratio][0].item() == 1
    assert attn_metadata.swa_local_indices_cuda[0, 0].item() == 0
    assert torch.all(attn_metadata.swa_local_indices_cuda[0, 1:] == -1)

    compressed_kv = torch.empty([1, kv_lora_rank], dtype=dtype, device=device).uniform_(-1, 1)
    k_pe = torch.empty([1, qk_rope_head_dim], dtype=dtype, device=device).uniform_(-1, 1)
    q_nope = torch.empty([1, local_num_heads, kv_lora_rank], dtype=dtype, device=device).uniform_(
        -1, 1
    )
    q_pe = torch.empty([1, local_num_heads, qk_rope_head_dim], dtype=dtype, device=device).uniform_(
        -1, 1
    )
    fused_q = torch.cat([q_nope, q_pe], dim=-1).view(1, local_num_heads * head_dim)
    latent_cache = torch.cat([compressed_kv, k_pe], dim=-1)

    softmax_stats_tensor = None

    result = layer.forward(
        fused_q.clone(),
        None,
        None,
        attn_metadata,
        attention_input_type=AttentionInputType.context_only,
        latent_cache=latent_cache,
        q_pe=q_pe,
        softmax_stats_tensor=softmax_stats_tensor,
    )

    rope_cos_sin = _create_rope_cos_sin(scenario, device)
    k_pe_ref = _rotate_k_pe_for_ctx(k_pe, rope_cos_sin, context_lengths)
    latent_cache_ref = torch.cat([compressed_kv, k_pe_ref], dim=-1)
    fused_q_rot = _rotate_fused_q_for_ctx(
        fused_q,
        rope_cos_sin,
        context_lengths,
        local_num_heads,
        kv_lora_rank,
        qk_rope_head_dim,
    )
    ref_result = calculate_deepseek_v4_ref_ctx_sparse(
        fused_q_rot,
        latent_cache_ref,
        None,
        scenario.window_size,
        None,
        context_lengths,
        local_num_heads,
        kv_lora_rank,
        v_head_dim,
        qk_nope_head_dim,
        qk_rope_head_dim,
        q_scaling,
        ratio,
        attn_sink=attn_sink,
    )

    torch.testing.assert_close(result, ref_result, atol=0.2, rtol=0.02)
    cache_manager.shutdown()


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
# The query width per generation request. Speculative decoding makes this the
# batch-wide `1 + draft_len`. Cover every context layout at width one, then the
# lower and upper speculative widths on the heterogeneous page-boundary layout.
# Pinning every case at width one left width-dependent strides in the DSA
# generation path untested: buffers are laid out at the static ceiling while the
# kernels are launched at the runtime width, and when the two disagree the result
# is either misattributed rows or a hang, never an error.
#
# Coverage limit, stated because it is not obvious and it matters: this test
# supplies `topk_indices` directly for the compress_ratio=4 layer, so
# `Indexer.forward` -- the paged-MQA-logits plus top-k path that consumes
# `kv_lens_expanded` / `block_table_expanded` / the DeepGEMM schedule -- never
# runs here. Those buffers are exactly where a wrong stride misattributes rows,
# so widening this parameterization does NOT by itself cover that. Verified
# empirically: reverting the stride fix leaves all original Cartesian cases
# green. What this does cover is the RoPE, KV-write, sparse-MLA and compressor
# paths at widths other than one, which was previously nothing at all.
@pytest.mark.parametrize(
    "context_lengths,generation_seq_len_q",
    [
        ([4399], 1),
        ([14, 508, 3947], 1),
        ([2, 1406, 3327], 1),
        ([14, 508, 3947], 2),
        ([14, 508, 3947], 6),
        ([14, 508, 3947], [1, 2, 4]),
        ([14, 508, 3947], [2, 2, 2]),
    ],
)
def test_deepseek_v4_sparse_mla(
    context_lengths: List[int], generation_seq_len_q: int | List[int], monkeypatch
):
    expected_rows = (
        sum(generation_seq_len_q)
        if isinstance(generation_seq_len_q, list)
        else len(context_lengths) * generation_seq_len_q
    )
    # On qualified SM100 the default generation backend must receive one row
    # per query token, including draft tokens from ragged requests.
    check_prims_rows = (
        expected_rows > len(context_lengths)
        and get_sm_version() == 100
        and not os.environ.get("TLLM_FMHA_LIBS")
        and get_prims_ts_toolchain_unsupported_reason() is None
    )
    rows_seen: set[int] = set()
    if check_prims_rows:
        original_forward = PrimsTSSparseMlaFmha.forward

        def record_rows(self, q, k, v, metadata, forward_args):
            rows_seen.add(q.shape[0])
            return original_forward(self, q, k, v, metadata, forward_args)

        monkeypatch.setattr(PrimsTSSparseMlaFmha, "forward", record_rows)

    _run_deepseek_v4_sparse_mla(context_lengths, generation_seq_len_q)

    if check_prims_rows:
        assert rows_seen == {expected_rows}, "PrimTS must serve all generation query rows"


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
# Large sinks hold up to most of the softmax mass; the small ones of the cases above stay below
# the tolerance even when dropped.
@pytest.mark.parametrize(
    "sinks,exports_softmax_stats",
    [("large", False), ("large", True), ("none", False), ("none", True)],
)
def test_deepseek_v4_sparse_mla_split_kv_reduction(
    monkeypatch, sinks: str, exports_softmax_stats: bool
):
    """The TRTLLM-Gen split-KV reduction adds the sink term and exports the softmax stats.

    PrimTS serves SM100 generation by default; it is turned off to keep these cases on TRTLLM-Gen.
    """
    monkeypatch.setenv("TLLM_FMHA_LIBS", "-prims_ts_sparse_mla")
    generation_fmhas: list[type] = []
    for fmha_cls in (PrimsTSSparseMlaFmha, TrtllmGenFmha):

        def spy_forward(self, q, k, v, metadata, forward_args, _forward=fmha_cls.forward):
            if forward_args.attention_input_type == AttentionInputType.generation_only:
                generation_fmhas.append(type(self))
            return _forward(self, q, k, v, metadata, forward_args)

        monkeypatch.setattr(fmha_cls, "forward", spy_forward)
    _run_deepseek_v4_sparse_mla([14, 508, 3947], 2, sinks, exports_softmax_stats)
    assert generation_fmhas and set(generation_fmhas) == {TrtllmGenFmha}, generation_fmhas


def _run_deepseek_v4_sparse_mla(
    context_lengths: List[int],
    generation_seq_len_q: int | List[int],
    sinks: str = "small",
    exports_softmax_stats: bool = False,
):
    num_generation_steps = 2
    is_ragged = isinstance(generation_seq_len_q, list)
    generation_lens = (
        generation_seq_len_q
        if isinstance(generation_seq_len_q, list)
        else [generation_seq_len_q] * len(context_lengths)
    )
    assert len(generation_lens) == len(context_lengths)
    max_generation_width = max(generation_lens)
    scenario = Scenario()
    device = torch.device("cuda")
    dtype = scenario.dtype

    qk_nope_head_dim = scenario.qk_nope_head_dim
    qk_rope_head_dim = scenario.qk_rope_head_dim
    v_head_dim = scenario.v_head_dim
    rope_append = scenario.rope_append
    # When rope_append is False, [448: 512) are used for qk_rope_head_dim
    kv_lora_rank = (
        scenario.kv_lora_rank - qk_rope_head_dim if not rope_append else scenario.kv_lora_rank
    )
    head_dim = kv_lora_rank + qk_rope_head_dim
    # When rope_append is False, use 64 heads
    num_heads = 64 if not rope_append else scenario.num_heads
    batch_size = len(context_lengths)
    max_context_len = max(context_lengths)
    max_seq_len = max_context_len + (num_generation_steps + 1) * max_generation_width
    total_ctx_tokens = sum(context_lengths)

    torch.manual_seed(42)

    # 1. Setup cache manager
    cache_manager, sparse_config = _create_cache_manager(scenario, context_lengths, max_seq_len)
    request_ids = list(range(batch_size))

    requests = [
        LlmRequest(
            request_id=i,
            max_new_tokens=num_generation_steps + 1,
            input_tokens=list(range(ctx_len)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        for i, ctx_len in enumerate(context_lengths)
    ]
    scheduled_batch = ScheduledRequests()
    for req in requests:
        scheduled_batch.append_context_request(req)
    for req in requests:
        cache_manager.prepare_context(req)
        cache_manager.resize_context(req, req.context_chunk_size)

    mapping = Mapping(world_size=1, tp_size=1, rank=0)

    # 2. Create RoPE cos/sin
    rope_cos_sin = _create_rope_cos_sin(scenario, device)

    # 3. Setup attention params
    pos_embd_params = _create_pos_embd_params(scenario)
    mla_params = MLAParams(
        q_lora_rank=scenario.q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        rope_append=rope_append,
        predicted_tokens_per_seq=1,
        hidden_size=scenario.hidden_size,
    )

    def yarn_get_mscale(scale=1, mscale=1):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    mscale_all_dim = pos_embd_params.rope.mscale_all_dim
    scaling_factor = pos_embd_params.rope.scale
    mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
    q_scaling = 1.0 / (mscale * mscale)

    # 4. Create attention layers
    layers = {}
    for layer_idx in TEST_LAYERS:
        layer = DeepseekV4TrtllmAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=1,
            q_scaling=q_scaling,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            sparse_attention_config=sparse_config,
            skip_create_weights_in_init=True,
        )
        layer.update_quant_config(None)
        layers[layer_idx] = layer

    # Install a per-layer attention sink
    attn_sinks: Dict[int, Optional[torch.Tensor]] = {}
    for layer_idx in TEST_LAYERS:
        if sinks == "none":
            attn_sinks[layer_idx] = None
            continue
        if sinks == "large":
            sink = torch.empty(num_heads, dtype=torch.float32, device=device).uniform_(3.0, 9.0)
        else:
            sink = torch.randn(num_heads, dtype=torch.float32, device=device).mul_(0.5)
        setattr(layers[layer_idx], "attn_sink", torch.nn.Parameter(sink, requires_grad=False))
        attn_sinks[layer_idx] = sink

    # 5. Create random inputs per layer
    inputs_per_layer = {}
    for layer_idx in TEST_LAYERS:
        ctx_compressed_kv = torch.cat(
            [
                torch.empty([ctx_len, kv_lora_rank], dtype=dtype, device=device).uniform_(-1, 1)
                for ctx_len in context_lengths
            ]
        )
        ctx_k_pe = torch.cat(
            [
                torch.empty([ctx_len, qk_rope_head_dim], dtype=dtype, device=device).uniform_(-1, 1)
                for ctx_len in context_lengths
            ]
        )
        ctx_q = torch.cat(
            [
                torch.empty(
                    [ctx_len, num_heads, kv_lora_rank],
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1)
                for ctx_len in context_lengths
            ]
        )
        ctx_q_pe = torch.cat(
            [
                torch.empty(
                    [ctx_len, num_heads, qk_rope_head_dim],
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1)
                for ctx_len in context_lengths
            ]
        )
        ctx_fused_q = torch.cat([ctx_q, ctx_q_pe], dim=-1).view(-1, num_heads * head_dim)

        gen_compressed_kv_list = [
            torch.cat(
                [
                    torch.empty(
                        [query_len, kv_lora_rank],
                        dtype=dtype,
                        device=device,
                    ).uniform_(-1, 1)
                    for query_len in generation_lens
                ]
            )
            for _ in range(num_generation_steps)
        ]
        gen_k_pe_list = [
            torch.cat(
                [
                    torch.empty(
                        [query_len, qk_rope_head_dim],
                        dtype=dtype,
                        device=device,
                    ).uniform_(-1, 1)
                    for query_len in generation_lens
                ]
            )
            for _ in range(num_generation_steps)
        ]
        gen_q_list = [
            torch.cat(
                [
                    torch.empty(
                        [query_len, num_heads, kv_lora_rank],
                        dtype=dtype,
                        device=device,
                    ).uniform_(-1, 1)
                    for query_len in generation_lens
                ]
            )
            for _ in range(num_generation_steps)
        ]
        gen_q_pe_list = [
            torch.cat(
                [
                    torch.empty(
                        [query_len, num_heads, qk_rope_head_dim],
                        dtype=dtype,
                        device=device,
                    ).uniform_(-1, 1)
                    for query_len in generation_lens
                ]
            )
            for _ in range(num_generation_steps)
        ]
        gen_fused_q_list = [
            torch.cat([gen_q_list[i], gen_q_pe_list[i]], dim=-1).view(-1, num_heads * head_dim)
            for i in range(num_generation_steps)
        ]

        inputs_per_layer[layer_idx] = {
            "ctx_compressed_kv": ctx_compressed_kv,
            "ctx_k_pe": ctx_k_pe,
            "ctx_q_pe": ctx_q_pe,
            "ctx_fused_q": ctx_fused_q,
            "gen_compressed_kv_list": gen_compressed_kv_list,
            "gen_k_pe_list": gen_k_pe_list,
            "gen_fused_q_list": gen_fused_q_list,
            "gen_q_pe_list": gen_q_pe_list,
        }

    # 6. Pre-fill COMPRESS buffers for layers with ratio > 1
    compress_ref_data: Dict[int, List[torch.Tensor]] = {}
    for layer_idx in TEST_LAYERS:
        ratio = scenario.compress_ratios[layer_idx]
        if ratio > 1:
            compress_ref_data[layer_idx] = _prefill_compress_buffer(
                cache_manager,
                layer_idx,
                context_lengths,
                request_ids,
                head_dim,
                device,
            )

    # 7. Context phase
    ctx_seq_lens = torch.tensor(context_lengths, dtype=torch.int)
    attn_metadata = DeepseekV4TrtllmAttentionMetadata(
        seq_lens=ctx_seq_lens,
        request_ids=request_ids,
        max_num_requests=batch_size,
        num_contexts=batch_size,
        prompt_lens=context_lengths,
        max_num_tokens=total_ctx_tokens,
        kv_cache_manager=cache_manager,
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[0] * batch_size,
        ),
        mapping=mapping,
        sparse_attention_config=sparse_config,
    )
    attn_metadata.prepare()

    latent_cache_ref_all: Dict[int, torch.Tensor] = {}
    for layer_idx in TEST_LAYERS:
        ratio = scenario.compress_ratios[layer_idx]
        print(f"\n--- Context phase: layer {layer_idx}, compress_ratio={ratio} ---")

        inp = inputs_per_layer[layer_idx]
        fused_q = inp["ctx_fused_q"]
        assert isinstance(fused_q, torch.Tensor)
        compressed_kv = inp["ctx_compressed_kv"]
        k_pe = inp["ctx_k_pe"]
        q_pe = inp["ctx_q_pe"]
        latent_cache = torch.cat([compressed_kv, k_pe], dim=-1)

        # Build topk_indices for ratio=4
        topk_indices = None
        if ratio == 4:
            token_positions = []
            for ctx_len in context_lengths:
                token_positions.extend(range(ctx_len))
            topk_indices = _build_compressed_topk_indices(
                token_positions, ratio, scenario.index_topk, device
            )

        # Forward through the attention layer
        result = layers[layer_idx].forward(
            fused_q.clone(),
            None,
            None,
            attn_metadata,
            attention_input_type=AttentionInputType.context_only,
            latent_cache=latent_cache,
            q_pe=q_pe,
            sparse_backend_args=SparseBackendForwardArgs(topk_indices=topk_indices),
        )

        # Reference computation
        k_pe_ref = _rotate_k_pe_for_ctx(k_pe, rope_cos_sin, context_lengths)
        latent_cache_ref = torch.cat([compressed_kv, k_pe_ref], dim=-1)
        fused_q_rot = _rotate_fused_q_for_ctx(
            fused_q,
            rope_cos_sin,
            context_lengths,
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim,
        )
        ref_result = calculate_deepseek_v4_ref_ctx_sparse(
            fused_q_rot,
            latent_cache_ref,
            compress_ref_data.get(layer_idx),
            scenario.window_size,
            topk_indices,
            context_lengths,
            num_heads,
            kv_lora_rank,
            v_head_dim,
            qk_nope_head_dim,
            qk_rope_head_dim,
            q_scaling,
            ratio,
            attn_sink=attn_sinks[layer_idx],
        )

        latent_cache_ref_all[layer_idx] = latent_cache_ref

        # Check results
        print(f"  Output shape: {result.shape}")
        print(
            f"  Output mean: {result.abs().mean().item():.6f}, max: {result.abs().max().item():.6f}"
        )
        print(
            f"  Ref mean: {ref_result.abs().mean().item():.6f}, "
            f"max: {ref_result.abs().max().item():.6f}"
        )
        diff = (result - ref_result).abs()
        print(f"  Diff mean: {diff.mean().item():.6f}, max: {diff.max().item():.6f}")

        assert torch.allclose(result, ref_result, atol=0.2, rtol=0.02), (
            f"Context phase mismatch at layer {layer_idx} (ratio={ratio}): "
            f"max diff={diff.max().item():.6f}"
        )
        print("  PASSED")

    for req, ctx_len in zip(requests, context_lengths):
        req.context_current_position = ctx_len
        req.add_new_token(ctx_len, 0)
    cache_manager.update_context_resources(scheduled_batch)

    # 8. Generation steps
    for step in range(num_generation_steps):
        print(f"\n=== Generation step {step + 1} ===")
        for request, query_len in zip(requests, generation_lens):
            _allocate_kv_cache_for_generation(cache_manager, [request], num_new_tokens=query_len)

        cached_lens = [
            ctx_len + step * query_len
            for ctx_len, query_len in zip(context_lengths, generation_lens)
        ]
        kv_lens = [cl + query_len for cl, query_len in zip(cached_lens, generation_lens)]

        # Grow compressed ref data: as KV length increases, new compressed
        # tokens appear. Simulate this by appending random data.
        for layer_idx in TEST_LAYERS:
            ratio = scenario.compress_ratios[layer_idx]
            if ratio > 1 and layer_idx in compress_ref_data:
                _grow_compress_buffer_for_generation(
                    cache_manager,
                    layer_idx,
                    request_ids,
                    head_dim,
                    device,
                    kv_lens,
                    compress_ref_data[layer_idx],
                )

        gen_seq_lens = torch.tensor(generation_lens, dtype=torch.int)
        total_gen_tokens = sum(generation_lens)

        def create_gen_metadata(ragged: bool) -> DeepseekV4TrtllmAttentionMetadata:
            metadata = DeepseekV4TrtllmAttentionMetadata(
                seq_lens=gen_seq_lens,
                request_ids=request_ids,
                max_num_requests=batch_size,
                num_contexts=0,
                prompt_lens=context_lengths,
                max_num_tokens=batch_size * MAX_GENERATION_SEQ_LEN_Q,
                kv_cache_manager=cache_manager,
                kv_cache_params=KVCacheParams(
                    use_cache=True,
                    num_cached_tokens_per_seq=cached_lens,
                ),
                mapping=mapping,
                enable_flash_mla=torch.cuda.get_device_capability() == (9, 0),
                sparse_attention_config=sparse_config,
                enable_ragged_verification=ragged,
            )
            # Keep the persistent allocation ceiling independent of this
            # step's query lengths, as in update_spec_dec_param.
            metadata.max_draft_tokens = MAX_GENERATION_SEQ_LEN_Q - 1
            metadata.runtime_tokens_per_gen_step = max_generation_width
            metadata.ragged_verify_lens = generation_lens.copy() if ragged else None
            metadata._create_kv_lens_2d_buffer()
            metadata.create_expanded_buffers()
            for ratio, position_ids in metadata.compressed_position_ids_cuda.items():
                required_capacity = batch_size * math.ceil(MAX_GENERATION_SEQ_LEN_Q / ratio)
                assert position_ids.numel() >= required_capacity
            metadata.prepare()
            return metadata

        gen_metadata = create_gen_metadata(is_ragged)
        if is_ragged:
            expected_rows = torch.tensor(
                [
                    cl + j + 1
                    for cl, length in zip(cached_lens, generation_lens)
                    for j in range(length)
                ],
                dtype=torch.int32,
                device=device,
            )
            torch.testing.assert_close(
                gen_metadata.ragged_row_kv_lens(total_gen_tokens), expected_rows
            )
            torch.testing.assert_close(
                gen_metadata.token_major_gen_view().sequence_length, expected_rows
            )
            gen_metadata.on_update_kv_lens()
            torch.testing.assert_close(
                gen_metadata.ragged_row_kv_lens(total_gen_tokens), expected_rows
            )
            torch.testing.assert_close(
                gen_metadata.token_major_gen_view().sequence_length, expected_rows
            )
        uniform_metadata = (
            create_gen_metadata(False) if is_ragged and len(set(generation_lens)) == 1 else None
        )

        for layer_idx in TEST_LAYERS:
            ratio = scenario.compress_ratios[layer_idx]
            print(f"\n--- Gen step {step + 1}: layer {layer_idx}, compress_ratio={ratio} ---")

            inp = inputs_per_layer[layer_idx]
            fused_q = inp["gen_fused_q_list"][step]
            q_pe = inp["gen_q_pe_list"][step]
            compressed_kv = inp["gen_compressed_kv_list"][step]
            k_pe = inp["gen_k_pe_list"][step]
            latent_cache = torch.cat([compressed_kv, k_pe], dim=-1)

            uniform_q = uniform_q_pe = uniform_latent = None
            if uniform_metadata is not None:
                uniform_q = fused_q.clone()
                uniform_q_pe = q_pe.clone()
                uniform_latent = latent_cache.clone()

            # Prepare generation-specific tensors
            # New ragged cases use the metadata prefix hook consumed by the
            # module; retain the existing in-kernel preparation cases too.
            if is_ragged:
                cu_q_seqlens, cu_kv_seqlens = gen_metadata.mla_prepare_scheduler_buffers(num_heads)
            else:
                num_seqs = gen_metadata.kv_lens_cuda_runtime.size(0)
                cu_q_seqlens = torch.empty(num_seqs + 1, dtype=torch.int32, device=device)
                cu_kv_seqlens = torch.empty(num_seqs + 1, dtype=torch.int32, device=device)
            fmha_scheduler_counter = torch.empty(1, dtype=torch.uint32, device=device)

            layers[layer_idx].mla_rope_generation(
                fused_q,
                q_pe,
                latent_cache,
                gen_metadata,
                cu_q_seqlens,
                cu_kv_seqlens,
                fmha_scheduler_counter,
                None,  # mla_bmm1_scale
                None,  # mla_bmm2_scale
                None,  # quant_q_buffer
                precomputed_cu_seqlens=is_ragged,
            )

            # Build topk_indices for ratio=4. One row per *query token*, not
            # per request: query token j of a request cached at L sits at
            # position L + j and so sees a different number of compressed
            # tokens. Collapsing that to one row per request is the same
            # uniform-window assumption this test is parameterized to break.
            topk_indices = None
            if ratio == 4:
                topk_indices = _build_compressed_topk_indices(
                    [
                        cached_len + j
                        for cached_len, query_len in zip(cached_lens, generation_lens)
                        for j in range(query_len)
                    ],
                    ratio,
                    scenario.index_topk,
                    device,
                )

            softmax_stats = (
                torch.empty(total_gen_tokens, num_heads, 2, dtype=torch.float32, device=device)
                if exports_softmax_stats
                else None
            )
            result = layers[layer_idx].forward(
                fused_q,
                None,
                None,
                gen_metadata,
                attention_input_type=AttentionInputType.generation_only,
                latent_cache=latent_cache,
                q_pe=q_pe,
                cu_q_seqlens=cu_q_seqlens,
                cu_kv_seqlens=cu_kv_seqlens,
                fmha_scheduler_counter=fmha_scheduler_counter,
                sparse_backend_args=SparseBackendForwardArgs(topk_indices=topk_indices),
                softmax_stats_tensor=softmax_stats,
            )

            if uniform_metadata is not None:
                uniform_cu_q = torch.empty(batch_size + 1, dtype=torch.int32, device=device)
                uniform_cu_kv = torch.empty_like(uniform_cu_q)
                uniform_counter = torch.empty_like(fmha_scheduler_counter)
                layers[layer_idx].mla_rope_generation(
                    uniform_q,
                    uniform_q_pe,
                    uniform_latent,
                    uniform_metadata,
                    uniform_cu_q,
                    uniform_cu_kv,
                    uniform_counter,
                    None,
                    None,
                    None,
                )
                uniform_result = layers[layer_idx].forward(
                    uniform_q,
                    None,
                    None,
                    uniform_metadata,
                    attention_input_type=AttentionInputType.generation_only,
                    latent_cache=uniform_latent,
                    q_pe=uniform_q_pe,
                    cu_q_seqlens=uniform_cu_q,
                    cu_kv_seqlens=uniform_cu_kv,
                    fmha_scheduler_counter=uniform_counter,
                    sparse_backend_args=SparseBackendForwardArgs(topk_indices=topk_indices),
                )
                torch.testing.assert_close(result, uniform_result, atol=0.2, rtol=0.02)

            # Reference: apply RoPE separately, then compute attention
            fused_q_rot, new_latent = _rotate_gen_inputs(
                fused_q,
                q_pe,
                compressed_kv,
                k_pe,
                rope_cos_sin,
                cached_lens,
                num_heads,
                kv_lora_rank,
                qk_rope_head_dim,
                seq_lens_q=generation_lens,
            )
            ref_result, new_latent_cache, ref_lse = calculate_deepseek_v4_ref_gen_sparse(
                fused_q_rot,
                new_latent,
                latent_cache_ref_all[layer_idx],
                compress_ref_data.get(layer_idx),
                topk_indices,
                scenario.window_size,
                cached_lens,
                num_heads,
                kv_lora_rank,
                v_head_dim,
                qk_nope_head_dim,
                qk_rope_head_dim,
                q_scaling,
                ratio,
                attn_sink=attn_sinks[layer_idx],
                seq_lens_q=generation_lens,
                return_lse=True,
            )
            latent_cache_ref_all[layer_idx] = new_latent_cache

            print(f"  Output shape: {result.shape}")
            print(
                f"  Output mean: {result.abs().mean().item():.6f}, "
                f"max: {result.abs().max().item():.6f}"
            )
            print(
                f"  Ref mean: {ref_result.abs().mean().item():.6f}, "
                f"max: {ref_result.abs().max().item():.6f}"
            )
            diff = (result - ref_result).abs()
            print(f"  Diff mean: {diff.mean().item():.6f}, max: {diff.max().item():.6f}")

            assert torch.allclose(result, ref_result, atol=0.2, rtol=0.02), (
                f"Gen step {step + 1} mismatch at layer {layer_idx} "
                f"(ratio={ratio}): max diff={diff.max().item():.6f}"
            )
            if sinks != "small":
                rel_l2 = (
                    (result.float() - ref_result.float()).norm() / ref_result.float().norm()
                ).item()
                assert rel_l2 <= 0.02, f"layer {layer_idx}: relative L2 error {rel_l2:.4f}"
            if exports_softmax_stats:
                # The stats hold the max logit and the sum of exp(logit - max), sink included.
                lse = softmax_stats[..., 0] + softmax_stats[..., 1].log()
                torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=0)
            print("  PASSED")

    cache_manager.shutdown()
    print("\nAll tests passed!")


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
@pytest.mark.parametrize("context_lengths", [[14, 508, 3947]])
def test_deepseek_v4_sparse_mla_mixed_batch(context_lengths: List[int]):
    scenario = Scenario()
    device = torch.device("cuda")
    dtype = scenario.dtype
    generation_seq_len_q = 1

    qk_nope_head_dim = scenario.qk_nope_head_dim
    qk_rope_head_dim = scenario.qk_rope_head_dim
    v_head_dim = scenario.v_head_dim
    rope_append = scenario.rope_append
    kv_lora_rank = (
        scenario.kv_lora_rank - qk_rope_head_dim if not rope_append else scenario.kv_lora_rank
    )
    head_dim = kv_lora_rank + qk_rope_head_dim
    num_heads = 64 if not rope_append else scenario.num_heads
    mscale = scenario.rope_mscale
    q_scaling = 1.0 / (mscale * mscale)

    batch_size = len(context_lengths)
    assert batch_size >= 2
    num_ctx = 1
    num_gen = batch_size - num_ctx
    max_context_len = max(context_lengths)
    max_seq_len = max_context_len + 2 * generation_seq_len_q
    total_ctx_tokens = context_lengths[0]
    total_gen_tokens = num_gen * generation_seq_len_q
    total_mixed_tokens = total_ctx_tokens + total_gen_tokens

    torch.manual_seed(42)

    # 1. Setup cache, layers, RoPE
    cache_manager, sparse_config = _create_cache_manager(scenario, context_lengths, max_seq_len)
    request_ids = list(range(batch_size))

    requests = [
        LlmRequest(
            request_id=i,
            max_new_tokens=2,
            input_tokens=list(range(ctx_len)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        for i, ctx_len in enumerate(context_lengths)
    ]
    scheduled_batch = ScheduledRequests()
    for req in requests:
        scheduled_batch.append_context_request(req)
    for req in requests:
        cache_manager.prepare_context(req)
        cache_manager.resize_context(req, req.context_chunk_size)

    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    rope_cos_sin = _create_rope_cos_sin(scenario, device)
    pos_embd_params = _create_pos_embd_params(scenario)
    mla_params = MLAParams(
        q_lora_rank=scenario.q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        rope_append=rope_append,
        predicted_tokens_per_seq=1,
    )

    layers = {}
    for li in TEST_LAYERS:
        layer = DeepseekV4TrtllmAttention(
            layer_idx=li,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=scenario.num_kv_heads,
            q_scaling=q_scaling,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            sparse_attention_config=sparse_config,
            dtype=dtype,
        )
        layer.update_quant_config(None)
        layers[li] = layer

    attn_sinks: Dict[int, torch.Tensor] = {}
    for li in TEST_LAYERS:
        sink = torch.randn(num_heads, dtype=torch.float32, device=device).mul_(0.5)
        setattr(layers[li], "attn_sink", torch.nn.Parameter(sink, requires_grad=False))
        attn_sinks[li] = sink

    # 2. Pre-fill KV cache for gen requests (1..N) — all layers, all ratios.
    gen_ctx_lengths = context_lengths[num_ctx:]
    gen_request_ids = request_ids[num_ctx:]
    gen_total_ctx = sum(gen_ctx_lengths)

    prefill_fused_q = torch.empty(
        [gen_total_ctx, num_heads * head_dim], dtype=dtype, device=device
    ).uniform_(-1, 1)
    prefill_k_pe = torch.empty(
        [gen_total_ctx, qk_rope_head_dim], dtype=dtype, device=device
    ).uniform_(-1, 1)
    prefill_q_pe = torch.empty(
        [gen_total_ctx, num_heads, qk_rope_head_dim], dtype=dtype, device=device
    ).uniform_(-1, 1)
    prefill_compressed_kv = torch.empty(
        [gen_total_ctx, kv_lora_rank], dtype=dtype, device=device
    ).uniform_(-1, 1)
    prefill_latent = torch.cat([prefill_compressed_kv, prefill_k_pe], dim=-1)

    prefill_metadata = DeepseekV4TrtllmAttentionMetadata(
        seq_lens=torch.tensor(gen_ctx_lengths, dtype=torch.int),
        request_ids=gen_request_ids,
        max_num_requests=num_gen,
        num_contexts=num_gen,
        prompt_lens=gen_ctx_lengths,
        max_num_tokens=gen_total_ctx,
        kv_cache_manager=cache_manager,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0] * num_gen),
        mapping=mapping,
        sparse_attention_config=sparse_config,
    )
    prefill_metadata.prepare()
    for li in TEST_LAYERS:
        ratio = scenario.compress_ratios[li]
        prefill_topk = None
        if ratio == 4:
            positions = []
            for cl in gen_ctx_lengths:
                positions.extend(range(cl))
            prefill_topk = _build_compressed_topk_indices(
                positions, ratio, scenario.index_topk, device
            )
        layers[li].forward(
            prefill_fused_q.clone(),
            None,
            None,
            prefill_metadata,
            attention_input_type=AttentionInputType.context_only,
            latent_cache=prefill_latent,
            q_pe=prefill_q_pe,
            sparse_backend_args=SparseBackendForwardArgs(topk_indices=prefill_topk),
        )

    gen_requests = requests[1:]
    gen_prefill_batch = ScheduledRequests()
    gen_prefill_batch.context_requests_last_chunk = gen_requests
    for req, ctx_len in zip(gen_requests, gen_ctx_lengths):
        req.context_current_position = ctx_len
        req.add_new_token(ctx_len, 0)
    cache_manager.update_context_resources(gen_prefill_batch)

    # Pre-fill COMPRESS buffers for ratio > 1.
    compress_ref_data: Dict[int, List[torch.Tensor]] = {}
    for li in TEST_LAYERS:
        ratio = scenario.compress_ratios[li]
        if ratio > 1:
            compress_ref_data[li] = _prefill_compress_buffer(
                cache_manager,
                li,
                gen_ctx_lengths,
                gen_request_ids,
                head_dim,
                device,
            )

    # 3. Allocate 1 gen step for gen requests.
    _allocate_kv_cache_for_generation(cache_manager, gen_requests)
    gen_cached_lens = gen_ctx_lengths

    # Grow compress buffers for gen step.
    gen_kv_lens = [cl + generation_seq_len_q for cl in gen_cached_lens]
    for li in TEST_LAYERS:
        ratio = scenario.compress_ratios[li]
        if ratio > 1 and li in compress_ref_data:
            _grow_compress_buffer_for_generation(
                cache_manager,
                li,
                gen_request_ids,
                head_dim,
                device,
                gen_kv_lens,
                compress_ref_data[li],
            )

    # 4. Mixed metadata: request 0 = context, requests 1..N = generation.
    mixed_seq_lens = [context_lengths[0]] + [generation_seq_len_q] * num_gen
    mixed_cached_lens = [0, *gen_cached_lens]
    mixed_metadata = DeepseekV4TrtllmAttentionMetadata(
        seq_lens=torch.tensor(mixed_seq_lens, dtype=torch.int),
        request_ids=request_ids,
        max_num_requests=batch_size,
        num_contexts=num_ctx,
        prompt_lens=context_lengths,
        max_num_tokens=total_mixed_tokens,
        kv_cache_manager=cache_manager,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=mixed_cached_lens),
        mapping=mapping,
        enable_flash_mla=torch.cuda.get_device_capability() == (9, 0),
        sparse_attention_config=sparse_config,
    )
    mixed_metadata.prepare()

    # 5. Per-layer forward + verify (mirrors forward_sparse_mla).
    for li in TEST_LAYERS:
        ratio = scenario.compress_ratios[li]
        print(f"\n--- Mixed: layer {li}, compress_ratio={ratio} ---")

        # Random inputs
        ctx_q_nope = torch.empty(
            [total_ctx_tokens, num_heads, kv_lora_rank], dtype=dtype, device=device
        ).uniform_(-1, 1)
        ctx_q_pe = torch.empty(
            [total_ctx_tokens, num_heads, qk_rope_head_dim], dtype=dtype, device=device
        ).uniform_(-1, 1)
        ctx_fused_q = torch.cat([ctx_q_nope, ctx_q_pe], dim=-1).view(-1, num_heads * head_dim)
        ctx_k_pe = torch.empty(
            [total_ctx_tokens, qk_rope_head_dim], dtype=dtype, device=device
        ).uniform_(-1, 1)
        ctx_compressed_kv = torch.empty(
            [total_ctx_tokens, kv_lora_rank], dtype=dtype, device=device
        ).uniform_(-1, 1)
        ctx_latent = torch.cat([ctx_compressed_kv, ctx_k_pe], dim=-1)

        gen_fused_q = torch.empty(
            [total_gen_tokens, num_heads * head_dim], dtype=dtype, device=device
        ).uniform_(-1, 1)
        gen_q_pe = torch.empty(
            [total_gen_tokens, num_heads, qk_rope_head_dim], dtype=dtype, device=device
        ).uniform_(-1, 1)
        gen_compressed_kv = torch.empty(
            [total_gen_tokens, kv_lora_rank], dtype=dtype, device=device
        ).uniform_(-1, 1)
        gen_k_pe = torch.empty(
            [total_gen_tokens, qk_rope_head_dim], dtype=dtype, device=device
        ).uniform_(-1, 1)
        gen_latent = torch.cat([gen_compressed_kv, gen_k_pe], dim=-1)

        output = torch.empty(
            [total_mixed_tokens, num_heads * v_head_dim], dtype=dtype, device=device
        )

        # topk_indices for ratio=4
        ctx_topk = gen_topk = None
        if ratio == 4:
            ctx_positions = list(range(context_lengths[0]))
            ctx_topk = _build_compressed_topk_indices(
                ctx_positions, ratio, scenario.index_topk, device
            )
            gen_topk = _build_compressed_topk_indices(
                [kv - 1 for kv in [cl + generation_seq_len_q for cl in gen_cached_lens]],
                ratio,
                scenario.index_topk,
                device,
            )

        # Context forward → output[:total_ctx_tokens]
        layers[li].forward(
            ctx_fused_q.clone(),
            None,
            None,
            mixed_metadata,
            attention_input_type=AttentionInputType.context_only,
            output=output[:total_ctx_tokens],
            latent_cache=ctx_latent,
            q_pe=ctx_q_pe,
            sparse_backend_args=SparseBackendForwardArgs(topk_indices=ctx_topk),
        )

        # Generation forward → output[total_ctx_tokens:]
        num_seqs = mixed_metadata.kv_lens_cuda_runtime.size(0)
        cu_q = torch.empty(num_seqs + 1, dtype=torch.int32, device=device)
        cu_kv = torch.empty(num_seqs + 1, dtype=torch.int32, device=device)
        counter = torch.empty(1, dtype=torch.uint32, device=device)
        layers[li].mla_rope_generation(
            gen_fused_q,
            gen_q_pe,
            gen_latent,
            mixed_metadata,
            cu_q,
            cu_kv,
            counter,
            None,
            None,
            None,
        )
        layers[li].forward(
            gen_fused_q,
            None,
            None,
            mixed_metadata,
            attention_input_type=AttentionInputType.generation_only,
            output=output[total_ctx_tokens:total_mixed_tokens],
            latent_cache=gen_latent,
            q_pe=gen_q_pe,
            cu_q_seqlens=cu_q,
            cu_kv_seqlens=cu_kv,
            fmha_scheduler_counter=counter,
            sparse_backend_args=SparseBackendForwardArgs(topk_indices=gen_topk),
        )

        # Context reference
        ctx_k_pe_ref = _rotate_k_pe_for_ctx(ctx_k_pe, rope_cos_sin, [context_lengths[0]])
        ctx_latent_ref = torch.cat([ctx_compressed_kv, ctx_k_pe_ref], dim=-1)
        ctx_q_rot = _rotate_fused_q_for_ctx(
            ctx_fused_q,
            rope_cos_sin,
            [context_lengths[0]],
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim,
        )
        ctx_ref = calculate_deepseek_v4_ref_ctx_sparse(
            ctx_q_rot,
            ctx_latent_ref,
            None,
            scenario.window_size,
            ctx_topk,
            [context_lengths[0]],
            num_heads,
            kv_lora_rank,
            v_head_dim,
            qk_nope_head_dim,
            qk_rope_head_dim,
            q_scaling,
            ratio,
            attn_sink=attn_sinks[li],
        )

        # Generation reference
        prefill_k_pe_ref = _rotate_k_pe_for_ctx(prefill_k_pe, rope_cos_sin, gen_ctx_lengths)
        gen_latent_ref = torch.cat([prefill_compressed_kv, prefill_k_pe_ref], dim=-1)
        gen_q_rot, new_latent = _rotate_gen_inputs(
            gen_fused_q,
            gen_q_pe,
            gen_compressed_kv,
            gen_k_pe,
            rope_cos_sin,
            gen_cached_lens,
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim,
        )
        gen_ref, _ = calculate_deepseek_v4_ref_gen_sparse(
            gen_q_rot,
            new_latent,
            gen_latent_ref,
            compress_ref_data.get(li),
            gen_topk,
            scenario.window_size,
            gen_cached_lens,
            num_heads,
            kv_lora_rank,
            v_head_dim,
            qk_nope_head_dim,
            qk_rope_head_dim,
            q_scaling,
            ratio,
            attn_sink=attn_sinks[li],
        )

        ctx_diff = (output[:total_ctx_tokens] - ctx_ref).abs()
        gen_diff = (output[total_ctx_tokens:] - gen_ref).abs()
        print(
            f"  Context:    diff mean={ctx_diff.mean().item():.6f}, max={ctx_diff.max().item():.6f}"
        )
        print(
            f"  Generation: diff mean={gen_diff.mean().item():.6f}, max={gen_diff.max().item():.6f}"
        )
        assert torch.allclose(output[:total_ctx_tokens], ctx_ref, atol=0.2, rtol=0.02), (
            f"Mixed ctx mismatch layer {li} ratio={ratio}: max diff={ctx_diff.max().item():.6f}"
        )
        assert torch.allclose(output[total_ctx_tokens:], gen_ref, atol=0.2, rtol=0.02), (
            f"Mixed gen mismatch layer {li} ratio={ratio}: max diff={gen_diff.max().item():.6f}"
        )
        print("  PASSED")

    cache_manager.shutdown()
    print("\nMixed batch test PASSED!")


@pytest.mark.parametrize("local_num_heads", [8, 16, 32])
def test_deepseek_v4_hopper_bf16_passes_native_small_heads(monkeypatch, local_num_heads: int):
    """The Hopper BF16 FlashMLA path passes native 8/16/32 query heads to the kernel, not 64."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import (
        flash_mla as dsv4_flash_mla,
    )

    seen_heads: list[int] = []

    def fake_flash_mla_sparse_fwd(q, kv, indices, scale, d_v=None):
        seen_heads.append(q.shape[1])
        return (
            torch.zeros((q.shape[0], q.shape[1], d_v), dtype=q.dtype),
            torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32),
            torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32),
        )

    monkeypatch.setattr(dsv4_flash_mla, "flash_mla_sparse_fwd", fake_flash_mla_sparse_fwd)

    num_tokens, window_size = 2, 4
    qk_head_dim, v_head_dim = 6, 4
    mla = object.__new__(dsv4_flash_mla.DeepSeekV4FlashMLA)
    mla._layer_idx = 0
    mla._compress_ratio = 1
    mla._num_heads = local_num_heads
    mla._qk_nope_head_dim = 4
    mla._qk_rope_head_dim = 2
    mla._kv_lora_rank = 4
    mla._v_head_dim = v_head_dim
    mla._attention = SimpleNamespace(attn_sink=None)
    mla._prepare_q_and_cache = lambda *args, **kwargs: None
    mla._prepare_pool_indices = lambda *args, **kwargs: (
        torch.zeros((num_tokens, window_size), dtype=torch.int32),
        1,
        window_size,
    )
    mla._prepare_bf16_pool = lambda pool, indices: (
        torch.zeros((indices.numel(), 1, qk_head_dim), dtype=torch.bfloat16),
        indices,
    )
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(
            get_buffers=lambda layer_idx, attention_type: torch.zeros(1, dtype=torch.uint8)
        )
    )
    q = torch.zeros((num_tokens, local_num_heads * qk_head_dim), dtype=torch.bfloat16)
    latent_cache = torch.zeros((num_tokens, qk_head_dim), dtype=torch.bfloat16)
    output = torch.zeros((num_tokens, local_num_heads * v_head_dim), dtype=torch.bfloat16)

    ret = mla._forward_bf16(q, latent_cache, metadata, output, None, 1.0, is_generation=False)

    assert ret is output
    assert seen_heads == [local_num_heads]


if __name__ == "__main__":
    _run_deepseek_v4_sparse_mla(context_lengths=[4399], generation_seq_len_q=1)
