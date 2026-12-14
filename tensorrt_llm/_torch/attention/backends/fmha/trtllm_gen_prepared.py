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
"""Direct prepared-query GQA and MLA decode entry points backed by native TrtllmGenFmha."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    MLAParams,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseRuntimeParams
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

from .phased import FmhaParams
from .trtllm_gen import TrtllmGenFmha
from .utils import pdl_wait_barrier

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

_COUNTER_ALIGNMENT = 8
_LOG2E = math.log2(math.e)
_MIN_MLA_WORKSPACE_BYTES = 32 * 1024 * 1024
_POOL_MAPPING = torch.zeros((1, 2), dtype=torch.int32)
_KV_TOTALS = torch.zeros(2, dtype=torch.int32)

_SM_COUNTS: Dict[int, int] = {}
_FP8_BMM1_SCALES: Dict[Tuple[float, int], torch.Tensor] = {}
_FP8_BMM2_SCALES: Dict[Tuple[float, int], torch.Tensor] = {}
_COUNTERS: Dict[int, torch.Tensor] = {}
_RETIRED_COUNTERS: List[torch.Tensor] = []


def _byte_workspace(workspace_buffer: torch.Tensor) -> torch.Tensor:
    """Return a 1-D uint8 tensor backed by ``workspace_buffer``; pass it directly when already 1-D uint8.

    ``AttentionVariant::growWorkspace`` resizes ``FmhaParams.workspace`` in place when a warmup call
    needs more bytes than the caller preallocated. Passing a fresh ``.view(torch.uint8).reshape(-1)``
    would resize only the temporary view and leave ``workspace_buffer.numel()`` unchanged, causing a
    subsequent CUDA-graph capture to hit ``checkNotCapturing("workspace growth")``.
    """
    if (
        workspace_buffer.dtype == torch.uint8
        and workspace_buffer.dim() == 1
        and workspace_buffer.is_contiguous()
    ):
        return workspace_buffer
    return workspace_buffer.view(torch.uint8).reshape(-1)


def _sync_resized_workspace(workspace_buffer: torch.Tensor, workspace: torch.Tensor) -> None:
    """Propagate in-place ``growWorkspace`` growth back to a non-1D-uint8 ``workspace_buffer``."""
    if workspace is workspace_buffer or workspace.numel() <= workspace_buffer.nbytes:
        return
    elem_size = workspace_buffer.element_size()
    needed = (workspace.numel() + elem_size - 1) // elem_size
    workspace_buffer.resize_(needed)


def _device_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else int(device.index)


def _sm_count(device_index: int) -> int:
    count = _SM_COUNTS.get(device_index)
    if count is None:
        count = torch.cuda.get_device_properties(device_index).multi_processor_count
        _SM_COUNTS[device_index] = count
    return count


def trtllm_gen_multi_ctas_kv_counter_bytes(num_requests: int, num_heads: int, sm_count: int) -> int:
    """Bytes of int32 multi-CTA KV counters matching AttentionVariant::getMultiCtasKvCounter."""
    n = max(num_heads * num_requests, sm_count)
    aligned = ((n + _COUNTER_ALIGNMENT - 1) // _COUNTER_ALIGNMENT) * _COUNTER_ALIGNMENT
    return aligned * 4


def trtllm_gen_mla_workspace_bytes(kv_lora_rank: int, sm_count: int) -> int:
    """Bytes of generation workspace required by TrtllmGenFmha<MLA> on ``sm_count`` SMs."""
    max_rows = 256 * sm_count
    scratch = max_rows * (8 + 2 * kv_lora_rank)
    aligned = ((scratch + 255) // 256) * 256
    return max(_MIN_MLA_WORKSPACE_BYTES, aligned)


def _default_counter(device_index: int, num_heads: int, max_num_requests: int) -> torch.Tensor:
    needed = (
        trtllm_gen_multi_ctas_kv_counter_bytes(max_num_requests, num_heads, _sm_count(device_index))
        // 4
    )
    counter = _COUNTERS.get(device_index)
    if counter is None or counter.numel() < needed:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "TRTLLM-Gen multi-CTA KV counter must be allocated before CUDA graph capture."
            )
        if counter is not None:
            _RETIRED_COUNTERS.append(counter)
        counter = torch.zeros(needed, dtype=torch.int32, device=torch.device("cuda", device_index))
        _COUNTERS[device_index] = counter
    return counter


def _fp8_bmm1_scale_tensor(scale: Union[float, torch.Tensor], device_index: int) -> torch.Tensor:
    if isinstance(scale, torch.Tensor):
        s = scale.reshape(1).to(torch.float32)
        return torch.cat((s, s * _LOG2E))
    val = float(scale)
    key = (val, device_index)
    buf = _FP8_BMM1_SCALES.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "TRTLLM-Gen FP8 BMM1 scale tensor must be created before CUDA graph capture."
            )
        buf = torch.tensor(
            [val, val * _LOG2E], dtype=torch.float32, device=torch.device("cuda", device_index)
        )
        _FP8_BMM1_SCALES[key] = buf
    return buf


def _fp8_bmm2_scale_tensor(scale: Union[float, torch.Tensor], device_index: int) -> torch.Tensor:
    if isinstance(scale, torch.Tensor):
        return scale.reshape(1).to(torch.float32)
    val = float(scale)
    key = (val, device_index)
    buf = _FP8_BMM2_SCALES.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "TRTLLM-Gen FP8 BMM2 scale tensor must be created before CUDA graph capture."
            )
        buf = torch.tensor([val], dtype=torch.float32, device=torch.device("cuda", device_index))
        _FP8_BMM2_SCALES[key] = buf
    return buf


@dataclass
class _PreparedMeta:
    """Minimal AttentionMetadata stand-in consumed by native prepared-query generation."""

    max_num_requests: int
    max_seq_len: int
    max_context_length: int
    kv_cache_block_offsets: torch.Tensor
    host_kv_cache_pool_pointers: torch.Tensor
    host_kv_cache_pool_mapping: torch.Tensor = _POOL_MAPPING
    max_num_sequences: Optional[int] = None
    cache_indirection: Optional[torch.Tensor] = None
    is_cross: bool = False
    effective_beam_width: int = 1
    max_context_q_len_override: Optional[int] = None
    is_spec_decoding_enabled: bool = False
    is_spec_dec_tree: bool = False
    force_prepare_spec_dec_tree_mask: bool = False
    max_total_draft_tokens: Optional[int] = None
    trtllm_gen_jit_warmup: bool = False
    helix_position_offsets: Optional[torch.Tensor] = None
    helix_is_inactive_rank: Optional[torch.Tensor] = None
    block_ids_per_seq: Optional[torch.Tensor] = None
    flash_mla_tile_scheduler_metadata: Optional[torch.Tensor] = None
    flash_mla_num_splits: Optional[torch.Tensor] = None
    use_paged_context_fmha: bool = False
    num_sparse_topk: int = 0
    helix_spec_tokens_valid: bool = False
    kv_lens_runtime: Optional[torch.Tensor] = None
    prompt_lens_cpu_runtime: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if self.max_num_sequences is None:
            self.max_num_sequences = self.max_num_requests


@functools.lru_cache(maxsize=64)
def _gqa_attention(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    fp8_kv: bool,
    q_scaling: float,
) -> Tuple["TrtllmAttention", TrtllmGenFmha]:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    del device_index
    quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8) if fp8_kv else None
    attn = TrtllmAttention(
        layer_idx=0,
        num_heads=num_heads,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        quant_config=quant_config,
        q_scaling=q_scaling,
        predicted_tokens_per_seq=1,
    )
    return attn, TrtllmGenFmha(attn)


@functools.lru_cache(maxsize=64)
def _mla_attention(
    device_index: int,
    num_heads: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    fp8_kv: bool,
    q_scaling: float,
) -> Tuple["TrtllmAttention", TrtllmGenFmha]:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    del device_index
    quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8) if fp8_kv else None
    mla_params = MLAParams(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=kv_lora_rank,
        rope_append=True,
        predicted_tokens_per_seq=1,
    )
    attn = TrtllmAttention(
        layer_idx=0,
        num_heads=num_heads,
        head_dim=kv_lora_rank + qk_rope_head_dim,
        num_kv_heads=1,
        quant_config=quant_config,
        q_scaling=q_scaling,
        predicted_tokens_per_seq=1,
        mla_params=mla_params,
    )
    return attn, TrtllmGenFmha(attn)


def _gqa_pool_layout(
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[int, int, int, torch.dtype, int, int]:
    """Return ``(base_ptr, num_kv_heads, tokens_per_block, dtype, page_mult, v_offset)`` for an HND pool.

    Validates that K and V share one backing storage with whole-page strides so logical page ``p``
    maps to K sub-page ``p * page_mult`` and V sub-page ``p * page_mult + v_offset``.
    """
    if isinstance(kv_cache, tuple):
        k_pool, v_pool = kv_cache
    else:
        k_pool, v_pool = kv_cache[:, 0], kv_cache[:, 1]
    if k_pool.dim() != 4 or v_pool.dim() != 4:
        raise ValueError(
            f"trtllm_gen_gqa_decode expects 4-D HND K/V views, got {k_pool.shape} and {v_pool.shape}."
        )
    sub = k_pool[0].numel()
    mult, rem = divmod(int(k_pool.stride(0)), sub)
    v_off, rem_v = divmod((v_pool.data_ptr() - k_pool.data_ptr()) // k_pool.element_size(), sub)
    if (
        rem != 0
        or rem_v != 0
        or mult <= 0
        or v_off < 0
        or v_pool.untyped_storage().data_ptr() != k_pool.untyped_storage().data_ptr()
        or v_pool.stride() != k_pool.stride()
        or k_pool.dtype != v_pool.dtype
        or not k_pool[0].is_contiguous()
        or not v_pool[0].is_contiguous()
    ):
        raise ValueError(
            "trtllm_gen_gqa_decode needs K and V page views of one pool with whole-page strides."
        )
    return (
        k_pool.data_ptr(),
        int(k_pool.shape[1]),
        int(k_pool.shape[2]),
        k_pool.dtype,
        mult,
        v_off,
    )


def _mla_pool_page_mult(kv_cache: torch.Tensor) -> int:
    """Whole-page stride multiple of ``kv_cache``'s leading page dimension."""
    if kv_cache.dim() < 3 or not kv_cache[0].is_contiguous():
        raise ValueError(
            f"trtllm_gen_mla_decode expects contiguous pages of shape [P, ..., page, D], got {kv_cache.shape}."
        )
    sub = kv_cache[0].numel()
    mult, rem = divmod(int(kv_cache.stride(0)), sub)
    if rem != 0 or mult <= 0:
        raise ValueError(
            "trtllm_gen_mla_decode requires a whole-page stride(0), "
            f"got stride={kv_cache.stride(0)} for page numel={sub}."
        )
    return mult


def _expand_shared_gqa_block_table(
    block_tables: torch.Tensor, page_mult: int, v_offset: int
) -> torch.Tensor:
    """Convert shared [B, max_pages] page ids to [B, 2, max_pages] using the pool's actual page stride."""
    k_pages = block_tables.to(torch.int32) * page_mult
    return torch.stack((k_pages, k_pages + v_offset), dim=1).contiguous()


def trtllm_gen_gqa_decode(
    query: torch.Tensor,
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    *,
    bmm1_scale: Union[float, torch.Tensor],
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    q_len_per_req: int = 1,
    return_lse: bool = False,
    lse: Optional[torch.Tensor] = None,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
    uses_shared_paged_kv_idx: bool = True,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run native TrtllmGenFmha<MHA> generation on a prepared query over an HND paged KV cache.

    Supports both single-token (including folded-head) and multi-token causal/windowed decode,
    returning base-2 LSE when ``return_lse`` is True.
    """
    kv_pool_ptr, num_kv_heads, tokens_per_block, kv_dtype, page_mult, v_offset = _gqa_pool_layout(
        kv_cache
    )

    batch = int(seq_lens.shape[0])
    num_tokens = batch * int(q_len_per_req)
    q_3d = query.reshape(num_tokens, -1, query.shape[-1]).contiguous()
    num_heads_q = int(q_3d.shape[1])
    head_dim = int(q_3d.shape[2])
    device_index = _device_index(q_3d.device)

    if out is None:
        out_dtype = torch.bfloat16 if kv_dtype == torch.float8_e4m3fn else q_3d.dtype
        out = torch.empty(query.shape, dtype=out_dtype, device=q_3d.device)
    out_3d = out.view(num_tokens, num_heads_q, head_dim)

    fp8_kv = kv_dtype == torch.float8_e4m3fn
    if fp8_kv:
        prepared_bmm1_scale = _fp8_bmm1_scale_tensor(bmm1_scale, device_index)
        prepared_bmm2_scale = _fp8_bmm2_scale_tensor(bmm2_scale, device_index)
        q_scaling = 1.0
    else:
        if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
            raise ValueError(
                "trtllm_gen_gqa_decode requires Python float bmm1_scale/bmm2_scale for non-FP8 caches."
            )
        prepared_bmm1_scale = None
        prepared_bmm2_scale = None
        q_scaling = 1.0 / (float(bmm1_scale) * math.sqrt(head_dim))

    built_metadata = False
    if block_tables.dim() == 2 and uses_shared_paged_kv_idx:
        kv_table = _expand_shared_gqa_block_table(block_tables, page_mult, v_offset)
        built_metadata = True
    else:
        kv_table = block_tables.to(torch.int32).contiguous()
        built_metadata = kv_table is not block_tables
    seq_lens_i32 = seq_lens.to(torch.int32)
    if seq_lens_i32 is not seq_lens:
        built_metadata = True

    # Keep the op key's base head count within the generation probe's 32x ratio; pass the actual
    # (possibly folded) head count via FmhaParams.num_heads_q.
    base_num_heads = num_heads_q if num_heads_q // num_kv_heads <= 32 else num_kv_heads
    attn, fmha = _gqa_attention(
        device_index, base_num_heads, num_kv_heads, head_dim, fp8_kv, q_scaling
    )
    meta = _PreparedMeta(
        max_num_requests=batch,
        max_seq_len=max(int(max_seq_len), 1),
        max_context_length=int(q_len_per_req),
        kv_cache_block_offsets=kv_table,
        host_kv_cache_pool_pointers=torch.tensor([[kv_pool_ptr, 0]], dtype=torch.int64),
    )

    if return_lse and lse is None:
        lse = torch.empty((num_tokens, num_heads_q), dtype=torch.float32, device=q_3d.device)
    lse_buf = lse if return_lse else None

    counter = (
        multi_ctas_kv_counter_buffer.view(torch.int32)
        if multi_ctas_kv_counter_buffer is not None
        else _default_counter(device_index, num_heads_q, batch)
    )
    max_window = max(int(kv_table.shape[-1]) * tokens_per_block, int(max_seq_len), 1)
    cyclic_window = int(window_left) + 1 if int(window_left) >= 0 else max_window
    activation = q_3d if q_3d.dtype in (torch.bfloat16, torch.float16) else out_3d

    if built_metadata:
        pdl_wait_barrier(kv_table)

    workspace = _byte_workspace(workspace_buffer)
    fmha.run_generation(
        FmhaParams(
            attn=attn,
            meta=meta,
            fwd=AttentionForwardArgs(
                output=out_3d,
                attention_input_type=AttentionInputType.generation_only,
                is_fused_qkv=True,
            ),
            workspace=workspace,
            qkv_input=activation.reshape(num_tokens, -1),
            output=out_3d,
            sequence_lengths=seq_lens_i32,
            context_lengths=seq_lens_i32,
            host_total_kv_lens=_KV_TOTALS,
            input_seq_length=int(q_len_per_req),
            max_past_kv_length=int(max_seq_len),
            max_attention_window_size=max_window,
            cyclic_attention_window_size=cyclic_window,
            num_tokens=num_tokens,
            tokens_per_block=tokens_per_block,
            kv_factor=2,
            batch_size=batch,
            num_requests=batch,
            num_gen_tokens=num_tokens,
            local_layer_idx=0,
            prepared_query=q_3d,
            num_heads_q=num_heads_q,
            prepared_bmm1_scale=prepared_bmm1_scale,
            prepared_bmm2_scale=prepared_bmm2_scale,
            kv_block_table=kv_table,
            multi_ctas_kv_counter=counter,
            softmax_lse=lse_buf,
        )
    )
    _sync_resized_workspace(workspace_buffer, workspace)
    if not fp8_kv and float(bmm2_scale) != 1.0:
        out_3d.mul_(float(bmm2_scale))
    if return_lse:
        assert lse_buf is not None
        return out, lse_buf
    return out


def trtllm_gen_mla_decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    workspace_buffer: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    *,
    sparse_mla_top_k: int = 0,
    sparse_mla_top_k_lens: Optional[torch.Tensor] = None,
    bmm1_scale: Union[float, torch.Tensor] = 1.0,
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    out: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    lse: Optional[torch.Tensor] = None,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run native TrtllmGenFmha<MLA> generation on a prepared absorbed-MLA query.

    Supports dense paged MLA and static/dynamic token-sparse MLA (both 576/512 RoPE+NoPE and
    512/512 NoPE), BF16 or FP8 KV caches, and optional base-2 LSE output.
    """
    if query.dim() == 4:
        batch, q_len_per_req, num_heads, head_dim = (int(x) for x in query.shape)
        out_shape: Tuple[int, ...] = (batch, q_len_per_req, num_heads, int(kv_lora_rank))
    elif query.dim() == 3:
        batch = int(seq_lens.shape[0])
        num_tokens_in, num_heads, head_dim = (int(x) for x in query.shape)
        q_len_per_req = num_tokens_in // batch
        out_shape = (num_tokens_in, num_heads, int(kv_lora_rank))
    else:
        raise ValueError(f"Expected 3D or 4D MLA query, got shape {tuple(query.shape)}.")

    page_mult = _mla_pool_page_mult(kv_cache)
    num_tokens = batch * q_len_per_req
    q_3d = query.reshape(num_tokens, num_heads, head_dim).contiguous()
    device_index = _device_index(q_3d.device)
    tokens_per_block = int(kv_cache.shape[-2])
    fp8_kv = kv_cache.dtype == torch.float8_e4m3fn

    if out is None:
        out_dtype = torch.bfloat16 if fp8_kv else q_3d.dtype
        out = torch.empty(out_shape, dtype=out_dtype, device=q_3d.device)
    out_3d = out.view(num_tokens, num_heads, int(kv_lora_rank))

    if fp8_kv:
        prepared_bmm1_scale = _fp8_bmm1_scale_tensor(bmm1_scale, device_index)
        prepared_bmm2_scale = _fp8_bmm2_scale_tensor(bmm2_scale, device_index)
        q_scaling = 1.0
    else:
        if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
            raise ValueError(
                "trtllm_gen_mla_decode requires Python float bmm1_scale/bmm2_scale for non-FP8 caches."
            )
        prepared_bmm1_scale = None
        prepared_bmm2_scale = None
        q_scaling = 1.0 / (
            float(bmm1_scale) * math.sqrt(int(qk_nope_head_dim) + int(qk_rope_head_dim))
        )

    built_metadata = False
    bt_i32 = block_tables.to(torch.int32).contiguous()
    if bt_i32 is not block_tables:
        built_metadata = True
    seq_lens_i32 = seq_lens.to(torch.int32)
    if seq_lens_i32 is not seq_lens:
        built_metadata = True
    if int(sparse_mla_top_k) > 0:
        if page_mult != 1:
            raise ValueError(
                f"trtllm_gen_mla_decode sparse MLA requires a packed pool (page_mult=1), got page_mult={page_mult}."
            )
        sparse_indices = bt_i32.reshape(batch, -1)
        kv_table = sparse_indices.unsqueeze(1)
        sparse_lens_i32: Optional[torch.Tensor] = None
        if sparse_mla_top_k_lens is not None:
            sparse_lens_i32 = sparse_mla_top_k_lens.to(torch.int32).contiguous()
            if sparse_lens_i32 is not sparse_mla_top_k_lens:
                built_metadata = True
        sparse_runtime = SparseRuntimeParams(
            sparse_attn_indices=sparse_indices,
            sparse_attn_kv_lens=sparse_lens_i32,
        )
    else:
        if bt_i32.dim() == 3 and bt_i32.shape[1] == 2:
            kv_table = bt_i32
        else:
            bt_2d = bt_i32.reshape(batch, -1)
            if page_mult != 1:
                bt_2d = bt_2d * page_mult
            kv_table = torch.stack((bt_2d, bt_2d), dim=1).contiguous()
            built_metadata = True
        sparse_runtime = SparseRuntimeParams()

    attn, fmha = _mla_attention(
        device_index,
        num_heads,
        int(qk_nope_head_dim),
        int(kv_lora_rank),
        int(qk_rope_head_dim),
        fp8_kv,
        q_scaling,
    )
    meta = _PreparedMeta(
        max_num_requests=batch,
        max_seq_len=max(int(max_seq_len), 1),
        max_context_length=q_len_per_req,
        kv_cache_block_offsets=kv_table,
        host_kv_cache_pool_pointers=torch.tensor([[kv_cache.data_ptr(), 0]], dtype=torch.int64),
        num_sparse_topk=int(sparse_mla_top_k),
    )

    if return_lse and lse is None:
        lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q_3d.device)
    lse_buf = lse if return_lse else None

    counter = (
        multi_ctas_kv_counter_buffer.view(torch.int32)
        if multi_ctas_kv_counter_buffer is not None
        else _default_counter(device_index, num_heads, batch)
    )
    max_window = max(int(kv_table.shape[-1]) * tokens_per_block, int(max_seq_len), 1)
    activation = q_3d if q_3d.dtype in (torch.bfloat16, torch.float16) else out_3d

    if built_metadata:
        pdl_wait_barrier(kv_table)

    workspace = _byte_workspace(workspace_buffer)
    fmha.run_mla_generation(
        FmhaParams(
            attn=attn,
            meta=meta,
            fwd=AttentionForwardArgs(
                output=out_3d,
                attention_input_type=AttentionInputType.generation_only,
                is_fused_qkv=True,
                sparse_runtime_params=sparse_runtime,
            ),
            workspace=workspace,
            qkv_input=activation.reshape(num_tokens, -1),
            output=out_3d,
            sequence_lengths=seq_lens_i32,
            context_lengths=seq_lens_i32,
            host_total_kv_lens=_KV_TOTALS,
            input_seq_length=q_len_per_req,
            max_past_kv_length=int(max_seq_len),
            max_attention_window_size=max_window,
            cyclic_attention_window_size=max_window,
            num_tokens=num_tokens,
            tokens_per_block=tokens_per_block,
            kv_factor=1,
            batch_size=batch,
            num_requests=batch,
            num_gen_tokens=num_tokens,
            local_layer_idx=0,
            prepared_query=q_3d,
            num_heads_q=num_heads,
            prepared_bmm1_scale=prepared_bmm1_scale,
            prepared_bmm2_scale=prepared_bmm2_scale,
            kv_block_table=kv_table,
            multi_ctas_kv_counter=counter,
            softmax_lse=lse_buf,
        )
    )
    _sync_resized_workspace(workspace_buffer, workspace)
    if not fp8_kv and float(bmm2_scale) != 1.0:
        out_3d.mul_(float(bmm2_scale))
    if return_lse:
        assert lse_buf is not None
        return out, lse_buf
    return out


def trtllm_gen_batch_decode_with_kv_cache(
    *,
    query: torch.Tensor,
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    bmm1_scale: Union[float, torch.Tensor],
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    q_len_per_req: int = 1,
    uses_shared_paged_kv_idx: bool = True,
    return_lse: bool = False,
    lse: Optional[torch.Tensor] = None,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
    **_unused: object,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Drop-in native replacement for ``flashinfer.decode.trtllm_batch_decode_with_kv_cache``.

    Native launches take their PDL setting from ``TRTLLM_ENABLE_PDL`` (inserting a 1-CTA wait
    barrier whenever this helper builds a page table); ``enable_pdl`` is accepted for caller
    compatibility.
    """
    del enable_pdl
    return trtllm_gen_gqa_decode(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=workspace_buffer,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        window_left=window_left,
        out=out,
        q_len_per_req=q_len_per_req,
        return_lse=return_lse,
        lse=lse,
        multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


def trtllm_gen_batch_decode_with_kv_cache_mla(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    workspace_buffer: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    sparse_mla_top_k: int = 0,
    out: Optional[torch.Tensor] = None,
    bmm1_scale: Union[float, torch.Tensor] = 1.0,
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    *_unused: object,
    enable_pdl: Optional[bool] = None,
    sparse_mla_top_k_lens: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
    **_unused_kw: object,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Drop-in native replacement for ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla``.

    Native launches take their PDL setting from ``TRTLLM_ENABLE_PDL`` (inserting a 1-CTA wait
    barrier whenever this helper builds a page table); ``enable_pdl`` is accepted for caller
    compatibility.
    """
    del enable_pdl
    return trtllm_gen_mla_decode(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=workspace_buffer,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        sparse_mla_top_k=sparse_mla_top_k,
        sparse_mla_top_k_lens=sparse_mla_top_k_lens,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        out=out,
        return_lse=return_lse,
        lse=lse,
        multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
    )


__all__ = [
    "trtllm_gen_batch_decode_with_kv_cache",
    "trtllm_gen_batch_decode_with_kv_cache_mla",
    "trtllm_gen_gqa_decode",
    "trtllm_gen_mla_decode",
    "trtllm_gen_mla_workspace_bytes",
    "trtllm_gen_multi_ctas_kv_counter_bytes",
]
