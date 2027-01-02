# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Native TRTLLM-Gen context and decode for queries with K/V already in the cache."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseRuntimeParams
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.quantization.mode import QuantMode

from .phased import FmhaParams
from .trtllm_gen import TrtllmGenFmha
from .utils import pdl_wait_barrier

_LOG2E = math.log2(math.e)
_POOL_MAPPING = torch.zeros((1, 2), dtype=torch.int32, device="cpu")
_KV_TOTALS = torch.zeros(2, dtype=torch.int32, device="cpu")

_FP8_BMM1_SCALES: Dict[Tuple[float, int], torch.Tensor] = {}
_FP8_BMM2_SCALES: Dict[Tuple[float, int], torch.Tensor] = {}


def _byte_workspace(workspace_buffer: torch.Tensor) -> torch.Tensor:
    """Return a flat byte workspace and preserve the original tensor when possible.

    Native warmup can resize this tensor in place. A temporary view would hide
    the new size from the caller.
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
    if device.type != "cuda":
        raise ValueError("Prepared attention requires a CUDA query.")
    return torch.cuda.current_device() if device.index is None else int(device.index)


def _fp8_bmm1_scale_tensor(scale: Union[float, torch.Tensor], device_index: int) -> torch.Tensor:
    if isinstance(scale, torch.Tensor):
        if scale.device != torch.device("cuda", device_index):
            raise ValueError("bmm1_scale must be on the query's CUDA device.")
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
        if scale.device != torch.device("cuda", device_index):
            raise ValueError("bmm2_scale must be on the query's CUDA device.")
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
    """Metadata for native attention with prepared queries."""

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


@dataclass(frozen=True)
class _PreparedLayer:
    """Layer fields that native FmhaParams reads for a prepared launch.

    These calls select TRTLLM-Gen directly. They need no attention manager,
    preprocessor weights, position tables or process-wide planner registration.
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    q_scaling: float
    quant_mode: QuantMode
    context_fmha_head_dim_per_stage_kv: int = 0
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    rope_params: RopeParams = field(default_factory=RopeParams)
    layer_idx: int = 0
    context_last_rows_only: bool = False
    predicted_tokens_per_seq: int = 1
    skip_correction_threshold: float = 0.0
    uses_spcompress: bool = False
    q_lora_rank: int | None = None
    rope_append: bool = True
    rotary_inv_freq: torch.Tensor | None = None
    rotary_cos_sin: torch.Tensor | None = None
    position_embedding_type: PositionEmbeddingType = PositionEmbeddingType.learned_absolute
    skip_softmax_stat: torch.Tensor | None = None
    use_fp8_ds_mla: bool = False
    attention_chunk_size: int | None = None
    uses_dsa_sparse_mla: bool = False

    @property
    def is_mla_enable(self) -> bool:
        return self.kv_lora_rank is not None

    def out_head_size(self, is_gen_only: bool) -> int:
        if is_gen_only and self.kv_lora_rank is not None:
            return self.kv_lora_rank
        return self.v_head_dim


@functools.lru_cache(maxsize=64)
def _gqa_attention(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    fp8_kv: bool,
    q_scaling: float,
    head_dim_per_stage_kv: int = 0,
) -> Tuple[_PreparedLayer, TrtllmGenFmha]:
    del device_index
    if head_dim_per_stage_kv and head_dim % head_dim_per_stage_kv:
        raise ValueError("The K/V stage size must divide the head dimension.")
    attn = _PreparedLayer(
        num_heads=num_heads,
        head_dim=head_dim,
        v_head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        quant_mode=QuantMode.FP8_KV_CACHE if fp8_kv else QuantMode(0),
        q_scaling=q_scaling,
        context_fmha_head_dim_per_stage_kv=head_dim_per_stage_kv,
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
) -> Tuple[_PreparedLayer, TrtllmGenFmha]:
    del device_index
    attn = _PreparedLayer(
        num_heads=num_heads,
        head_dim=kv_lora_rank + qk_rope_head_dim,
        num_kv_heads=1,
        quant_mode=QuantMode.FP8_KV_CACHE if fp8_kv else QuantMode(0),
        q_scaling=q_scaling,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=kv_lora_rank,
        q_lora_rank=0,
    )
    return attn, TrtllmGenFmha(attn)


@functools.lru_cache(maxsize=64)
def _pool_pointer_descriptor(pool_ptr: int) -> torch.Tensor:
    """Cache the exact layer address. The descriptor never owns the device storage."""
    return torch.tensor([[pool_ptr, 0]], dtype=torch.int64, device="cpu")


def _validate_kv_cache(
    query: torch.Tensor, cache: torch.Tensor, *, allow_bf16_q_fp8_kv: bool = False
) -> None:
    if cache.shape[-1] != query.shape[-1]:
        raise ValueError("The KV cache head dimension must match the query head dimension.")
    mixed = (
        allow_bf16_q_fp8_kv and query.dtype == torch.bfloat16 and cache.dtype == torch.float8_e4m3fn
    )
    if (cache.dtype != query.dtype and not mixed) or cache.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        raise ValueError(
            f"Incompatible KV cache and query dtypes: {cache.dtype} and {query.dtype}."
        )
    if cache.device != query.device:
        raise ValueError("The KV cache must be on the query device.")


def _gqa_pool_layout(
    query: torch.Tensor,
    kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    *,
    allow_bf16_q_fp8_kv: bool = False,
) -> Tuple[int, int, int, torch.dtype, int, int]:
    """Return ``(base_ptr, num_kv_heads, tokens_per_block, dtype, page_mult, v_offset)`` for an HND pool.

    Validates that K and V share one backing storage with whole-page strides so logical page ``p``
    maps to K sub-page ``p * page_mult`` and V sub-page ``p * page_mult + v_offset``.
    """
    if isinstance(kv_cache, tuple):
        k_pool, v_pool = kv_cache
    else:
        if kv_cache.ndim != 5 or kv_cache.shape[1] != 2:
            raise ValueError(
                "Expected a GQA KV cache of shape [pages, 2, heads, tokens, head_dim]."
            )
        k_pool, v_pool = kv_cache[:, 0], kv_cache[:, 1]
    if k_pool.ndim != 4 or k_pool.shape != v_pool.shape or k_pool.numel() == 0:
        raise ValueError(
            f"Expected matching nonempty 4-D HND K/V views, got {k_pool.shape} and {v_pool.shape}."
        )
    if k_pool.dtype != v_pool.dtype:
        raise ValueError("K and V cache dtypes must match.")
    _validate_kv_cache(query, k_pool, allow_bf16_q_fp8_kv=allow_bf16_q_fp8_kv)
    _validate_kv_cache(query, v_pool, allow_bf16_q_fp8_kv=allow_bf16_q_fp8_kv)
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
        or not k_pool[0].is_contiguous()
        or not v_pool[0].is_contiguous()
    ):
        raise ValueError(
            "Prepared GQA needs K and V page views of one pool with whole-page strides."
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
    if kv_cache.dim() < 3 or kv_cache.numel() == 0 or not kv_cache[0].is_contiguous():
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


def trtllm_gen_paged_context(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q: torch.Tensor,
    cu_kv: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    out: torch.Tensor,
    *,
    causal: bool,
    shared_page_ids: bool = False,
    head_dim_per_stage_kv: int | None = None,
    allow_nvrtc: bool = True,
    bmm1_scale: torch.Tensor | None = None,
    bmm2_scale: torch.Tensor | None = None,
) -> bool:
    """Run native paged context on prepared queries, without RoPE or cache writes.

    Shared IDs address K/V pairs in a 5-D HND cache. Separate plane IDs can
    also address a flat 4-D pool. A fixed FP8 stage can require a precompiled
    kernel. Return False without writing output when that probe fails.
    """
    if head_dim_per_stage_kv is not None and head_dim_per_stage_kv <= 0:
        raise ValueError("head_dim_per_stage_kv must be > 0")
    if not allow_nvrtc:
        if head_dim_per_stage_kv is None:
            raise ValueError("A precompiled-only query needs a fixed K/V stage.")
        if torch._subclasses.fake_tensor.is_fake(query):
            return False
    if query.ndim != 3 or query.numel() == 0 or not 0 < max_q_len <= max_kv_len <= 2**31 - 1:
        raise ValueError("Expected nonempty packed queries and valid maximum lengths.")
    tokens, heads, dim = query.shape
    if kv_cache.ndim == 4:
        if shared_page_ids or not kv_cache.is_contiguous():
            raise ValueError("A flat HND pool needs contiguous pages and separate K/V indices.")
        _validate_kv_cache(query, kv_cache)
        planes, kv_heads, page_size, _ = kv_cache.shape
        pool_ptr = kv_cache.data_ptr()
    else:
        pool_ptr, kv_heads, page_size, _, stride, v_offset = _gqa_pool_layout(query, kv_cache)
        planes = (kv_cache.size(0) - 1) * stride + v_offset + 1
        if shared_page_ids:
            block_tables = _expand_shared_gqa_block_table(block_tables, stride, v_offset)
    if kv_heads == 0 or heads % kv_heads or not page_size or not planes:
        raise ValueError(
            "Expected nonempty KV pages and a positive KV head count dividing the query heads."
        )
    if block_tables.ndim != 3 or block_tables.size(1) != 2 or block_tables.numel() == 0:
        raise ValueError("Expected nonempty K/V tables with shape [batch, 2, pages].")
    batch = block_tables.size(0)
    if seq_lens.ndim != 1 or seq_lens.numel() < batch:
        raise ValueError("Expected at least one KV length per request.")
    if any(cu.ndim != 1 or cu.numel() < batch + 1 for cu in (cu_q, cu_kv)):
        raise ValueError("Cumulative Q and KV lengths need at least batch + 1 entries.")
    fp8 = query.dtype == torch.float8_e4m3fn
    if fp8:
        for scale, count in ((bmm1_scale, 2), (bmm2_scale, 1)):
            if (
                scale is None
                or scale.device != query.device
                or scale.dtype != torch.float32
                or not scale.is_contiguous()
                or scale.numel() < count
            ):
                raise ValueError("FP8 context requires device FP32 BMM1 and BMM2 scales.")
    elif head_dim_per_stage_kv is not None or bmm1_scale is not None or bmm2_scale is not None:
        raise ValueError("Explicit K/V stages and BMM scales require FP8 context.")
    if out.dtype != (torch.bfloat16 if fp8 else query.dtype):
        raise ValueError("Expected BF16 output for FP8 context or the query dtype otherwise.")
    attn, fmha = _gqa_attention(
        _device_index(query.device), heads, kv_heads, dim, fp8, 1.0, head_dim_per_stage_kv or 0
    )
    meta = _PreparedMeta(
        max_num_requests=batch,
        max_seq_len=max_kv_len,
        max_context_length=max_q_len,
        kv_cache_block_offsets=block_tables.contiguous(),
        host_kv_cache_pool_pointers=_pool_pointer_descriptor(pool_ptr),
        use_paged_context_fmha=True,
    )
    params = FmhaParams(
        attn=attn,
        meta=meta,
        fwd=AttentionForwardArgs(
            output=out,
            attention_input_type=AttentionInputType.context_only,
            attention_mask=PredefinedAttentionMask.CAUSAL
            if causal
            else PredefinedAttentionMask.FULL,
            is_fused_qkv=False,
            update_kv_cache=False,
            cu_q_seqlens=cu_q,
            cu_kv_seqlens=cu_kv,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
        ),
        workspace=query.new_empty((0,), dtype=torch.uint8),
        query_input=query,
        is_prepared_query=True,
        output=out,
        sequence_lengths=seq_lens,
        context_lengths=seq_lens,
        input_seq_length=max_q_len,
        max_past_kv_length=max_kv_len,
        max_attention_window_size=max_kv_len,
        cyclic_attention_window_size=max_kv_len,
        num_tokens=tokens,
        tokens_per_block=page_size,
        total_num_blocks=planes,
        kv_factor=2,
        batch_size=batch,
        num_requests=batch,
    )
    if not allow_nvrtc and not fmha.is_phase_supported(params, is_gen=False):
        return False
    if shared_page_ids or not block_tables.is_contiguous():
        pdl_wait_barrier(meta.kv_cache_block_offsets)
    fmha.run_context(params)
    return True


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
    return_softmax_stats: bool = False,
    lse: Optional[torch.Tensor] = None,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
    uses_shared_paged_kv_idx: bool = True,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run native TrtllmGenFmha<MHA> generation on a prepared query over an HND paged KV cache.

    Supports both single-token (including folded-head) and multi-token causal/windowed decode,
    returning base-2 LSE when ``return_lse`` is True. Caller-provided ``out`` must be contiguous.
    An optional ``lse`` buffer must be contiguous FP32 [num_tokens, num_heads] on the query device.
    An FP8 cache accepts either FP8 or BF16 queries. The BF16 path preserves the query precision.
    With ``return_softmax_stats``, return raw FP32 (max, sum) pairs for a fused reduction.
    """
    if return_softmax_stats and (return_lse or lse is not None):
        raise ValueError("Choose either compact LSE or raw softmax stats.")
    kv_pool_ptr, num_kv_heads, tokens_per_block, kv_dtype, page_mult, v_offset = _gqa_pool_layout(
        query, kv_cache, allow_bf16_q_fp8_kv=True
    )

    batch = int(seq_lens.shape[0])
    if block_tables.dim() == 2 and uses_shared_paged_kv_idx:
        kv_table = _expand_shared_gqa_block_table(block_tables, page_mult, v_offset)
    else:
        kv_table = block_tables.to(torch.int32).contiguous()
    if (
        kv_table.ndim != 3
        or kv_table.shape[:2] != (batch, 2)
        or kv_table.shape[2] == 0
        or kv_table.device != query.device
    ):
        raise ValueError(
            "The GQA page table must have shape [batch, 2, max_pages] on the query device."
        )
    built_metadata = kv_table is not block_tables
    num_tokens = batch * int(q_len_per_req)
    q_3d = query.reshape(num_tokens, -1, query.shape[-1]).contiguous()
    num_heads_q = int(q_3d.shape[1])
    head_dim = int(q_3d.shape[2])
    device_index = _device_index(q_3d.device)

    if out is None:
        out_dtype = torch.bfloat16 if kv_dtype == torch.float8_e4m3fn else q_3d.dtype
        out = torch.empty(query.shape, dtype=out_dtype, device=q_3d.device)
    elif not out.is_contiguous():
        raise ValueError("trtllm_gen_gqa_decode requires a contiguous out tensor.")
    out_3d = out.view(num_tokens, num_heads_q, head_dim)

    fp8_kv = kv_dtype == torch.float8_e4m3fn
    if fp8_kv:
        bmm1_scale_tensor = _fp8_bmm1_scale_tensor(bmm1_scale, device_index)
        bmm2_scale_tensor = _fp8_bmm2_scale_tensor(bmm2_scale, device_index)
        q_scaling = 1.0
    else:
        if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
            raise ValueError(
                "trtllm_gen_gqa_decode requires Python float bmm1_scale/bmm2_scale for non-FP8 caches."
            )
        bmm1_scale_tensor = None
        bmm2_scale_tensor = None
        q_scaling = 1.0 / (float(bmm1_scale) * math.sqrt(head_dim))

    seq_lens_i32 = seq_lens.to(torch.int32).contiguous()
    if seq_lens_i32 is not seq_lens:
        built_metadata = True

    # Keep the op key within the generation probe's 32x ratio. The kernel reads the
    # actual (possibly folded) head count from the prepared query.
    base_num_heads = num_heads_q if num_heads_q // num_kv_heads <= 32 else num_kv_heads
    attn, fmha = _gqa_attention(
        device_index, base_num_heads, num_kv_heads, head_dim, fp8_kv, q_scaling
    )
    meta = _PreparedMeta(
        max_num_requests=batch,
        max_seq_len=max(int(max_seq_len), 1),
        max_context_length=int(q_len_per_req),
        kv_cache_block_offsets=kv_table,
        host_kv_cache_pool_pointers=torch.tensor(
            [[kv_pool_ptr, 0]], dtype=torch.int64, device="cpu"
        ),
    )

    if return_lse and lse is None:
        lse = torch.empty((num_tokens, num_heads_q), dtype=torch.float32, device=q_3d.device)
    stats = lse if return_lse else None
    if return_softmax_stats:
        # The last tile may write past the live rows. Match the native LSE workspace guard.
        rows = num_tokens * num_heads_q
        guard_pairs = (1 << 20) // 8  # One MiB of float2 pairs.
        storage = torch.empty((rows + guard_pairs, 2), dtype=torch.float32, device=q_3d.device)
        stats = storage[:rows].view(num_tokens, num_heads_q, 2)

    counter = (
        multi_ctas_kv_counter_buffer.view(torch.int32)
        if multi_ctas_kv_counter_buffer is not None
        else None
    )
    max_window = max(int(kv_table.shape[-1]) * tokens_per_block, int(max_seq_len), 1)
    cyclic_window = int(window_left) + 1 if int(window_left) >= 0 else max_window

    if built_metadata:
        pdl_wait_barrier(kv_table)

    # Allocate GQA scratch in the graph pool during capture. A larger eager batch can
    # move the caller's workspace and invalidate the address that the graph recorded.
    if torch.cuda.is_current_stream_capturing():
        workspace = torch.empty(workspace_buffer.nbytes, dtype=torch.uint8, device=q_3d.device)
    else:
        workspace = _byte_workspace(workspace_buffer)
    fmha.run_generation(
        FmhaParams(
            attn=attn,
            meta=meta,
            fwd=AttentionForwardArgs(
                output=out_3d,
                attention_input_type=AttentionInputType.generation_only,
                is_fused_qkv=False,
                bmm1_scale=bmm1_scale_tensor,
                bmm2_scale=bmm2_scale_tensor,
                softmax_stats_tensor=stats,
                softmax_stats_is_lse=return_lse,
            ),
            workspace=workspace,
            query_input=q_3d,
            is_prepared_query=True,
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
            multi_ctas_kv_counter=counter,
        )
    )
    _sync_resized_workspace(workspace_buffer, workspace)
    if not fp8_kv and float(bmm2_scale) != 1.0:
        out_3d.mul_(float(bmm2_scale))
    if stats is not None:
        return out, stats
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
    Caller-provided ``out`` must be contiguous. An optional ``lse`` buffer must be contiguous
    FP32 [num_tokens, num_heads] on the query device.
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
    _validate_kv_cache(query, kv_cache)
    if head_dim != kv_lora_rank + qk_rope_head_dim:
        raise ValueError(
            "The MLA KV cache head dimension must equal kv_lora_rank + qk_rope_head_dim."
        )
    num_tokens = batch * q_len_per_req
    q_3d = query.reshape(num_tokens, num_heads, head_dim).contiguous()
    device_index = _device_index(q_3d.device)
    tokens_per_block = int(kv_cache.shape[-2])
    fp8_kv = kv_cache.dtype == torch.float8_e4m3fn

    if out is None:
        out_dtype = torch.bfloat16 if fp8_kv else q_3d.dtype
        out = torch.empty(out_shape, dtype=out_dtype, device=q_3d.device)
    elif not out.is_contiguous():
        raise ValueError("trtllm_gen_mla_decode requires a contiguous out tensor.")
    out_3d = out.view(num_tokens, num_heads, int(kv_lora_rank))

    if fp8_kv:
        bmm1_scale_tensor = _fp8_bmm1_scale_tensor(bmm1_scale, device_index)
        bmm2_scale_tensor = _fp8_bmm2_scale_tensor(bmm2_scale, device_index)
        q_scaling = 1.0
    else:
        if isinstance(bmm1_scale, torch.Tensor) or isinstance(bmm2_scale, torch.Tensor):
            raise ValueError(
                "trtllm_gen_mla_decode requires Python float bmm1_scale/bmm2_scale for non-FP8 caches."
            )
        bmm1_scale_tensor = None
        bmm2_scale_tensor = None
        q_scaling = 1.0 / (
            float(bmm1_scale) * math.sqrt(int(qk_nope_head_dim) + int(qk_rope_head_dim))
        )

    built_metadata = False
    bt_i32 = block_tables.to(torch.int32).contiguous()
    if bt_i32 is not block_tables:
        built_metadata = True
    seq_lens_i32 = seq_lens.to(torch.int32).contiguous()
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
        host_kv_cache_pool_pointers=torch.tensor(
            [[kv_cache.data_ptr(), 0]], dtype=torch.int64, device="cpu"
        ),
        num_sparse_topk=int(sparse_mla_top_k),
    )

    if return_lse and lse is None:
        lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q_3d.device)
    lse_buf = lse if return_lse else None

    counter = (
        multi_ctas_kv_counter_buffer.view(torch.int32)
        if multi_ctas_kv_counter_buffer is not None
        else None
    )
    max_window = max(int(kv_table.shape[-1]) * tokens_per_block, int(max_seq_len), 1)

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
                is_fused_qkv=False,
                bmm1_scale=bmm1_scale_tensor,
                bmm2_scale=bmm2_scale_tensor,
                softmax_stats_tensor=lse_buf,
                softmax_stats_is_lse=lse_buf is not None,
                sparse_runtime_params=sparse_runtime,
            ),
            workspace=workspace,
            query_input=q_3d,
            is_prepared_query=True,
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
            multi_ctas_kv_counter=counter,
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
    "trtllm_gen_paged_context",
]
