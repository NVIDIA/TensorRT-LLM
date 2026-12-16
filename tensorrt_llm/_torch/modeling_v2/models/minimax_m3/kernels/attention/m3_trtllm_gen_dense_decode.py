# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtllm-gen decode attention for MiniMax-M3's dense layers (0-2), for callers without attention metadata.

The in-tree MsaDecodeFmha runs these layers through
``sparse.minimax_m3.kernels.trtllm_gen_dense_decode`` on the step's
TrtllmAttentionMetadata. The modeling_v2 ops hold only the cache manager, the
slot table and the lengths, so this module stands in the metadata the native op
reads.

The layer's own native attention call cannot be reused as-is. It reaches the
pool through the layer's pool pointer and pool mapping, which assume each layer
contributes exactly K+V to a pool slot. M3 packs K+V for every layer of a group
into one slot, and sparse layers add an index-K sub-page on top, so there is no
uniform per-layer stride and _kv_pool_mapping_offset is only a ranking, not an
addressable offset. This module goes around that: it builds the flat sub-page
pool and [batch, 2, max_blocks] block table the kernel expects directly out of
M3's own slot geometry, then runs the native trtllm-gen generation
(TrtllmGenFmha) as a prepared-query call over that table, with the pool rooted
at this layer's K sub-page.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    check_decode_span_shape,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.paged_cache import (
    fp8_e4m3_saturate,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.trtllm_gen_dense_decode import (  # noqa: E501
    subpage_block_table,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

# The pool mapping of the one-pool table below: local layer 0 is layer 0 of pool 0.
_POOL_MAPPING = torch.zeros((1, 2), dtype=torch.int32)
# The [context, generation] KV totals of a call. Only context attention reads
# them; given, they keep the op from reducing the host KV lengths, which these
# callers do not have.
_KV_TOTALS = torch.zeros(2, dtype=torch.int32)


@dataclass
class _DenseDecodeMeta:
    """The attention metadata the native op reads, for one dense decode call.

    A prepared-query generation call reads only the batch bound, the page table
    and the pool, so this stands in for the step's TrtllmAttentionMetadata,
    which cannot address M3's pool (see the module docstring). Its pool table
    holds one pool whose primary pointer is this layer's K sub-page, so the
    native op's sub-page indexing matches the block table built here. Every
    other field is the value of a plain one-beam decode step without
    speculative decoding, cross attention, Helix or sparse attention.
    """

    max_num_requests: int
    max_seq_len: int
    max_context_length: int
    # Present so the op sees a paged KV cache; kv_block_table replaces its rows.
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
    # Host lengths; a generation call reads them only for the KV totals, which it passes.
    kv_lens_runtime: Optional[torch.Tensor] = None
    prompt_lens_cpu_runtime: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if self.max_num_sequences is None:
            self.max_num_sequences = self.max_num_requests


def _device_index(device: torch.device) -> int:
    """Device ordinal of device, resolving the current one where it has none."""
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.lru_cache(maxsize=None)
def _dense_attention(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    fp8_kv: bool,
    q_scaling: float,
) -> Tuple["TrtllmAttention", "TrtllmGenFmha"]:
    """The native attention layer of a dense decode call's geometry, and its trtllm-gen library.

    It describes the call alone rather than reusing the M3 layer's own
    attention, whose sparse configuration and KV quantization are those of the
    model's sparse layers, not of this layer's pool. Built once per geometry: a
    layer allocates its constant buffers on construction.
    """
    # Function-local: the attention backends reach this package through the
    # minimax_m3 package init, which a module-scope import here would cycle with.
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8.value) if fp8_kv else None
    with torch.cuda.device(device_index):
        attn = TrtllmAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=quant_config,
            q_scaling=q_scaling,
        )
    attn.local_layer_idx = 0
    return attn, TrtllmGenFmha(attn)


_FP8_SCALES: Dict[Tuple[float, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _fp8_scales(sm_scale: float, device_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Device BMM1 [softmax scale, softmax scale * log2(e)] and BMM2 [1] scales of an FP8 call.

    M3 stores unscaled E4M3, so only the softmax scale is folded in. The
    tensors are shared by every later call and graph with this key, so they are
    created and filled only on an eager call: made under CUDA graph capture,
    they would sit in that graph's pool and hold their values only once it
    replays.
    """
    key = (sm_scale, device_index)
    scales = _FP8_SCALES.get(key)
    if scales is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "The MiniMax-M3 dense decode FP8 scales must be created before CUDA graph "
                "capture: run the call eagerly first."
            )
        device = torch.device("cuda", device_index)
        bmm1 = torch.full((2,), sm_scale, dtype=torch.float32, device=device)
        bmm1[1:].mul_(math.log2(math.e))
        scales = (bmm1, torch.ones(1, dtype=torch.float32, device=device))
        _FP8_SCALES[key] = scales
    return scales


# Per device: cached SM count for sizing multi-CTA KV counters without driver queries on the hot path.
_SM_COUNTS: Dict[int, int] = {}
# Per device: zero-initialized multi-CTA KV counters; replaced tensors stay alive for captured graphs.
_MULTI_CTAS_KV_COUNTERS: Dict[int, torch.Tensor] = {}
_RETIRED_MULTI_CTAS_KV_COUNTERS: List[torch.Tensor] = []


def _multi_ctas_kv_counter(
    device_index: int, num_heads: int, max_num_sequences: int
) -> torch.Tensor:
    """Zero-initialized int32 multi-CTA KV counters sized like AttentionVariant::getMultiCtasKvCounter.

    Allocated only outside CUDA graph capture so it never sits in a graph's private memory pool;
    when an eager call needs more counters, the previous tensor is retired and kept alive for any
    graph that captured its address.
    """
    sm_count = _SM_COUNTS.get(device_index)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(device_index).multi_processor_count
        _SM_COUNTS[device_index] = sm_count
    needed = ((max(num_heads * max_num_sequences, sm_count) + 7) // 8) * 8
    counter = _MULTI_CTAS_KV_COUNTERS.get(device_index)
    if counter is None or counter.numel() < needed:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "The MiniMax-M3 dense decode multi-CTA KV counter must be allocated before CUDA "
                "graph capture: run the call eagerly first."
            )
        if counter is not None:
            _RETIRED_MULTI_CTAS_KV_COUNTERS.append(counter)
        counter = torch.zeros(needed, dtype=torch.int32, device=torch.device("cuda", device_index))
        _MULTI_CTAS_KV_COUNTERS[device_index] = counter
    return counter


# Per device: the workspace of eager calls, which the native op grows as calls need more.
_EAGER_WORKSPACES: Dict[int, torch.Tensor] = {}
# Per device: the workspace of calls under CUDA graph capture, allocated outside capture and never moved.
_GRAPH_WORKSPACES: Dict[int, torch.Tensor] = {}
# Ids of graph workspaces handed to at least one capture; only those need retiring on growth.
_CAPTURED_GRAPH_WORKSPACES: set[int] = set()
# Graph workspaces a larger one replaced after capture; the graphs captured on them still read them.
_RETIRED_GRAPH_WORKSPACES: List[torch.Tensor] = []


def _standalone_workspace(device_index: int) -> torch.Tensor:
    """The workspace of a call on device_index.

    The native op grows its workspace outside capture with ``resize_``, which
    moves the storage. A captured graph keeps the addresses it recorded, so
    graphs never share the eager workspace: eager calls prepare a non-graph-pool
    graph workspace (``_sync_graph_workspace``) at least as large as the eager
    one, and capture calls read that workspace without allocating inside any
    graph's private memory pool.
    """
    if torch.cuda.is_current_stream_capturing():
        graph = _GRAPH_WORKSPACES.get(device_index)
        if graph is None or graph.numel() == 0:
            raise RuntimeError(
                "The MiniMax-M3 dense decode graph workspace must be allocated before CUDA graph "
                "capture: run the call eagerly first."
            )
        _CAPTURED_GRAPH_WORKSPACES.add(id(graph))
        return graph
    eager = _EAGER_WORKSPACES.get(device_index)
    if eager is None:
        eager = torch.empty((0,), dtype=torch.uint8, device=torch.device("cuda", device_index))
        _EAGER_WORKSPACES[device_index] = eager
    return eager


def _sync_graph_workspace(device_index: int, eager: torch.Tensor) -> None:
    """Keep the non-graph-pool graph workspace on device_index at least as large as eager."""
    if eager.numel() == 0:
        return
    graph = _GRAPH_WORKSPACES.get(device_index)
    if graph is None or graph.numel() < eager.numel():
        if graph is not None and id(graph) in _CAPTURED_GRAPH_WORKSPACES:
            _RETIRED_GRAPH_WORKSPACES.append(graph)
        _GRAPH_WORKSPACES[device_index] = torch.empty_like(eager)


def minimax_m3_trtllm_gen_dense_decode(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache_manager,
    layer_idx: int,
    block_table: torch.Tensor,  # [batch, max_blocks] slot ids
    seq_lens: torch.Tensor,  # [batch] int32
    *,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    decode_query_len: int,
    max_seq_len: int,
    max_num_requests: int,
) -> None:
    """Full-context decode attention through the native trtllm-gen library, in place into output.

    The native op works in a per-device workspace (see _standalone_workspace),
    and owns its multi-CTA KV counters, sized for max_num_requests.
    """
    # The multi-CTA KV counters are sized against max_num_requests, so a batch
    # read out of a longer q would undersize them.
    check_decode_span_shape(
        "MiniMax-M3 trtllm-gen dense decode",
        int(q.shape[0]),
        int(seq_lens.shape[0]),
        decode_query_len,
    )

    kv_pool, subpages_per_slot = kv_cache_manager.get_kv_subpage_pool(layer_idx, "HND")
    num_tokens, num_heads, head_dim = (int(x) for x in q.shape)
    num_kv_heads, tokens_per_block = int(kv_pool.shape[1]), int(kv_pool.shape[2])
    batch = int(seq_lens.shape[0])
    device_index = _device_index(q.device)

    # The kernels share one dtype across q/k/v, so an FP8 pool needs FP8 Q. M3
    # stores unscaled E4M3, so this is a plain cast and a no-op when the fused
    # producer already emitted FP8.
    fp8_kv = kv_pool.dtype == torch.float8_e4m3fn
    if fp8_kv:
        prepared_query = fp8_e4m3_saturate(q)
        bmm1_scale, bmm2_scale = _fp8_scales(float(sm_scale), device_index)
    elif kv_pool.dtype == q.dtype:
        prepared_query, bmm1_scale, bmm2_scale = q, None, None
    else:
        raise ValueError(
            f"MiniMax-M3 dense decode got a {q.dtype} query for a {kv_pool.dtype} KV pool; "
            "a non-FP8 pool is read with a query of its own dtype."
        )
    from tensorrt_llm._torch.attention.backends.fmha.utils import pdl_wait_barrier

    subpage_table = subpage_block_table(
        block_table, subpages_per_slot, torch.cuda.is_current_stream_capturing()
    )
    pdl_wait_barrier(subpage_table)

    from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )

    # BF16/FP16 runs take the softmax scale from q_scaling; FP8 runs read the device scales.
    attn, fmha = _dense_attention(
        device_index,
        num_heads,
        num_kv_heads,
        head_dim,
        fp8_kv,
        1.0 / (float(sm_scale) * math.sqrt(head_dim)),
    )
    meta = _DenseDecodeMeta(
        max_num_requests=int(max_num_requests),
        max_seq_len=int(max_seq_len),
        max_context_length=int(decode_query_len),
        kv_cache_block_offsets=subpage_table,
        # [pool, (primary, secondary)]: the primary pool starts at this layer's K sub-page.
        host_kv_cache_pool_pointers=torch.tensor([[kv_pool.data_ptr(), 0]], dtype=torch.int64),
    )
    # The op names the activation dtype by its fused-QKV input; the kernel reads
    # only the prepared query, so a query already in FP8 is named by the output.
    activation = q if q.dtype in (torch.bfloat16, torch.float16) else output
    capturing = torch.cuda.is_current_stream_capturing()
    workspace = _standalone_workspace(device_index)
    counter = _multi_ctas_kv_counter(device_index, num_heads, max(int(max_num_requests), batch))
    # M3 dense layers are fully causal: a window covering both the page table
    # and the length bound never slides.
    window = max(int(subpage_table.shape[-1]) * tokens_per_block, int(max_seq_len))
    fmha.run_generation(
        FmhaParams(
            attn=attn,
            meta=meta,
            fwd=AttentionForwardArgs(
                output=output,
                attention_input_type=AttentionInputType.generation_only,
                is_fused_qkv=True,
            ),
            workspace=workspace,
            qkv_input=activation.reshape(num_tokens, num_heads * head_dim),
            output=output.view(num_tokens, num_heads, head_dim),
            sequence_lengths=seq_lens,
            context_lengths=seq_lens,
            host_total_kv_lens=_KV_TOTALS,
            input_seq_length=decode_query_len,
            max_past_kv_length=int(max_seq_len),
            max_attention_window_size=window,
            cyclic_attention_window_size=window,
            num_tokens=num_tokens,
            tokens_per_block=tokens_per_block,
            kv_factor=2,
            batch_size=batch,
            num_requests=batch,
            num_gen_tokens=num_tokens,
            local_layer_idx=0,
            prepared_query=prepared_query.contiguous(),
            prepared_bmm1_scale=bmm1_scale,
            prepared_bmm2_scale=bmm2_scale,
            kv_block_table=subpage_table,
            multi_ctas_kv_counter=counter,
        )
    )
    if not capturing:
        _sync_graph_workspace(device_index, workspace)


__all__ = ["minimax_m3_trtllm_gen_dense_decode"]
