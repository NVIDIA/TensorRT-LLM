# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM-5.3-Flash pool-compressed sparse MLA in the TRTLLM backend family.

The model projects queries and selects pools; this backend owns paged latent
and indexer state, pool-key updates, and sparse attention kernels. Selection arrives
as global latent-cache row IDs in GlmKpoolBackendForwardArgs.topk_rows.

Queries have no rotary component and are absorbed into the 512-wide latent
space. TRTLLM-GEN serves supported FP8 cache shapes and small BF16 TP generation
batches. Other shapes use FlashMLA, gathering and dequantizing FP8 cache rows
in bounded query chunks when needed. On SM120/SM121, FlashInfer's GLM53_NOPE
sparse MLA reads the selected FP8 rows, packed with inline scales in the same
bounded query chunks. Prepared GLM page tables and live TRTLLM lengths provide
the same cache contract for prefill, decode and verification.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch

from tensorrt_llm._torch.pyexecutor.config_utils import unwrap_glm5_next_text_config
from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.math_utils import ceil_div

from ...interface import (
    AttentionForwardArgs,
    AttentionInputType,
    MLAParams,
    PositionalEmbeddingParams,
    merge_attention_forward_args,
)
from ...trtllm import TrtllmAttention, TrtllmAttentionMetadata
from ..flashinfer_utils import (
    SPARSE_MLA_SPLIT_KV_TILE,
    allocate_sparse_mla_split_workspace,
    get_sparse_mla_op,
)
from .kernels import (
    append_paged_state_rows,
    gather_fp8_kv_rows,
    kpool_expand,
    kpool_score,
    kpool_score_fp8,
    kpool_update,
    merge_split_attention,
    pack_glm53_kv_rows,
)
from .metadata import Glm5NextMamba2Metadata
from .native_decode import GlmKpoolNativeDecode
from .params import INDEX_SENTINEL, GlmKpoolBackendForwardArgs, GlmKpoolSparseParams

try:
    from tensorrt_llm.flash_mla import flash_mla_sparse_fwd
except ImportError:
    flash_mla_sparse_fwd = None


def paged_slot_indices(
    block_table: torch.Tensor,
    positions: torch.Tensor,
    tokens_per_block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (page, within_page) indices for positions in a paged pool.

    block_table is [..., max_pages]; positions matches its leading dimensions.
    Use this pair to index [slots, tokens_per_block, ...] pools: V2 coalesced page
    strides may include other buffers, so flattening would copy or misaddress
    storage. Callers must supply valid positions.
    """
    page = torch.div(positions, tokens_per_block, rounding_mode="floor")
    offset = positions - page * tokens_per_block
    return torch.gather(block_table, -1, page), offset


def latent_pool_rows(latent_pool: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """View coalesced latent storage as uniformly strided [N, 1, dim] rows.

    Input is [slots, tokens_per_block, dim]. Returns (rows, base_row, rows_per_slot),
    with row_id = base_row + slot * rows_per_slot + within_page. Only valid latent
    row IDs or -1 sentinels may reach FlashMLA; storage also contains other buffers.
    No allocation or device work is needed, so the view is CUDA-graph safe.
    """
    dim = latent_pool.shape[-1]
    if latent_pool.stride(2) != 1 or latent_pool.stride(1) != dim:
        raise ValueError(
            "glm_kpool latent pool rows must be contiguous within a page; got "
            f"strides {tuple(latent_pool.stride())} for dim {dim}"
        )
    slot_stride = latent_pool.stride(0)
    offset = latent_pool.storage_offset()
    if slot_stride % dim or offset % dim:
        raise ValueError(
            f"glm_kpool latent pool slot stride {slot_stride} / storage offset "
            f"{offset} are not multiples of dim {dim}; the pool has no uniform "
            "row view and the coalesced layout assumption broke"
        )
    total_rows = latent_pool.untyped_storage().nbytes() // (dim * latent_pool.element_size())
    rows = torch.as_strided(latent_pool, (total_rows, 1, dim), (dim, dim, 1), storage_offset=0)
    return rows, offset // dim, slot_stride // dim


@dataclass(frozen=True)
class _GlmKpoolCacheState:
    """Layer-local pool views and prepared tables/lengths in context-first order.

    Pool views are [slots, tokens_per_block, dim]. Device tables and lengths retain
    their prepared addresses for CUDA graph replay.
    """

    latent_pool: torch.Tensor
    index_pool: torch.Tensor
    block_tables: torch.Tensor
    kv_lens: torch.Tensor
    tokens_per_block: int
    num_contexts: int


class GlmKpoolSparseAttention(TrtllmAttention):
    """NoPE k-pool MLA backend selected by SparseParams(algorithm="glm_kpool")."""

    sparse_params: GlmKpoolSparseParams

    Metadata = TrtllmAttentionMetadata

    #: FlashMLA tiles the top-k axis in blocks of 64 (``B_TOPK``); index rows
    #: are padded to that multiple with ``-1`` (invalid) entries, which is
    #: semantics-free by the kernel's own contract. Its SM90 sparse prefill
    #: walks two blocks per step and requires a multiple of 128.
    _KERNEL_TOPK_ALIGN = 64
    _SM90_KERNEL_TOPK_ALIGN = 128
    #: Calls with at most this many query tokens split the top-k axis on SM90.
    _SM90_SPLIT_TOPK_MAX_TOKENS = 16

    # FlashMLA instantiates 64/128 query heads. Pad TP-local heads to the next
    # size and discard the extra outputs; heads attend independently.
    _KERNEL_HEAD_COUNTS = (64, 128)

    # FlashInfer's SM120 GLM53_NOPE prefill instantiates these query-head counts.
    _SM120_KERNEL_HEAD_COUNTS = (8, 16, 32, 64)

    # Bound selected-KV staging independently of the configured context length.
    # At the published 2112-entry selection this uses 132 MiB of BF16 rows.
    _FP8_QUERY_CHUNK_SIZE = 64

    # FP32 elements one packed-context scoring call may hold: logits, their row
    # copy and gathered pool keys grow with the visible pools, which a fresh-prompt
    # profiling forward does not reach. plan_context_scores tiles calls to this
    # bound and runtime_workspace_fixed_bytes reserves it in KV-cache sizing.
    _CONTEXT_SCORE_ELEMENTS = 1 << 26

    @property
    def sparse_params(self) -> GlmKpoolSparseParams:
        return cast(GlmKpoolSparseParams, self.attn_layer_config.sparse_params)

    @staticmethod
    def _context_score_cost(
        rows: int, tables: int, pools: int, *, fp8: bool, head_dim: int, capacity_pools: int
    ) -> int:
        """FP32 elements a scoring call of ``rows`` rows over ``tables`` tables holds at once.

        Counts the buffers that grow with the visible ``pools``: the BF16 scorer's
        capacity-wide output, or every buffer :func:`kpool_score_fp8` keeps alive
        together -- the padded logits, a multi-table call's gather temporary and
        aligned row copy, and per gathered key its BF16 row, FP8 row, scale and
        int64 slot index.
        """
        if not fp8 or pools == 0:
            return rows * capacity_pools
        # fp8_mqa_logits pads each row to a multiple of 256 columns, plus 256.
        logits = -(-tables * pools // 256) * 256 + 256
        copy = max(1024, -(-pools // 64) * 64) + pools if tables > 1 else 0
        keys = tables * pools * (head_dim // 2 + head_dim // 4 + 3)
        # int64 pool positions, pages and offsets.
        return rows * (logits + copy) + keys + 6 * pools

    @classmethod
    def runtime_workspace_fixed_bytes(
        cls,
        model_config,
        mapping,
        *,
        max_batch_size: int,
        max_num_tokens: int,
        max_seq_len: int,
        enable_cuda_graph: bool,
    ) -> int:
        """Bytes of the largest scoring call plan_context_scores can emit for these capacities."""
        if max_num_tokens <= 0 or max_seq_len <= 0:
            return 0
        config = unwrap_glm5_next_text_config(model_config.pretrained_config)
        defaults = GlmKpoolSparseParams()
        kpool = getattr(config, "index_kpool", defaults.index_kpool)
        head_dim = getattr(config, "index_head_dim", defaults.index_head_dim)
        pools = -(-max_seq_len // kpool)
        tables = max(1, min(max_batch_size, max_num_tokens))

        def cost(rows: int, tables: int, fp8: bool) -> int:
            return cls._context_score_cost(
                rows, tables, pools, fp8=fp8, head_dim=head_dim, capacity_pools=pools
            )

        largest = max(cost(max_num_tokens, tables, True), cost(max_num_tokens, 1, False))
        # Calls fit the budget, except that a single row is never split.
        bound = max(cls._CONTEXT_SCORE_ELEMENTS, cost(1, 1, True), cost(1, 1, False))
        return min(largest, bound) * 4

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        quant_config=None,
        q_scaling: float | None = None,
        pos_embd_params: PositionalEmbeddingParams | None = None,
        mla_params: MLAParams | None = None,
        skip_create_weights_in_init: bool = False,
        attention_chunk_size: int | None = None,
        sparse_params: GlmKpoolSparseParams | None = None,
        dtype: torch.dtype | None = None,
        aux_stream: torch.cuda.Stream | None = None,
        **kwargs,
    ) -> None:
        # dtype/aux_stream arrive from the standard create_attention kwargs;
        # this branch has no dtype-dependent weights and no side stream.
        del dtype, aux_stream
        # The engine-level construction path passes the llmapi config object;
        # keep it (as DSA does) without forwarding it into the base class.
        self.sparse_attention_config = kwargs.pop("sparse_attention_config", None)
        if sparse_params is None:
            raise ValueError("sparse_params is required for GlmKpoolSparseAttention")
        if not isinstance(sparse_params, GlmKpoolSparseParams):
            raise TypeError(
                f"GlmKpoolSparseAttention needs GlmKpoolSparseParams, got {type(sparse_params)}"
            )
        if mla_params is None:
            raise ValueError("glm_kpool requires MLA parameters from create_attention")
        if head_dim != mla_params.kv_lora_rank:
            raise ValueError(
                "glm_kpool consumes absorbed latent-space queries: head_dim "
                f"({head_dim}) must equal kv_lora_rank ({mla_params.kv_lora_rank})"
            )
        if pos_embd_params is not None:
            raise ValueError(
                "glm_kpool is fully NoPE; positional embedding parameters have no "
                "meaning on this branch"
            )
        if mla_params.qk_rope_head_dim != 0:
            raise ValueError(
                f"glm_kpool is fully NoPE; got qk_rope_head_dim={mla_params.qk_rope_head_dim}"
            )
        TrtllmAttention.__init__(
            self,
            layer_idx,
            num_heads,
            head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=quant_config,
            q_scaling=q_scaling,
            pos_embd_params=None,
            mla_params=mla_params,
            skip_create_weights_in_init=skip_create_weights_in_init,
            attention_chunk_size=attention_chunk_size,
            sparse_params=sparse_params,
            **kwargs,
        )
        if self.num_kv_heads != 1:
            raise ValueError(
                f"glm_kpool latent cache is MQA-style (one KV head), got {self.num_kv_heads}"
            )
        #: Softmax scale of the *unabsorbed* q . k product over
        #: ``qk_nope_head_dim``; absorption reassociates the matmuls but the
        #: score scale is unchanged.
        self.softmax_scale = float(self.attn_layer_config.qk_nope_head_dim) ** -0.5
        self._native_decode = GlmKpoolNativeDecode()
        self._kernel_topk_align = (
            self._SM90_KERNEL_TOPK_ALIGN if get_sm_version() == 90 else self._KERNEL_TOPK_ALIGN
        )
        self._kernel_output_width = sparse_params.kernel_output_width(self._kernel_topk_align)
        #: The SM90 sparse kernel runs one CTA per query token, so a decode-sized
        #: call occupies a handful of SMs; split its top-k axis across CTAs.
        self._split_topk = get_sm_version() == 90
        #: ``softmax_scale * kv_scale_quant_orig`` for the native FP8 kernel, read to
        #: the host once outside CUDA graph capture (the KV scale is fixed after
        #: construction). A float lets the kernel take it as an argument, without a
        #: per-call device multiply.
        self._native_bmm1_scale: float | None = None
        #: Packed context rows score pools in FP8 with DeepGEMM MQA logits on SM90 and
        #: SM100-family GPUs; TRTLLM_GLM_INDEXER_BF16=1 keeps the BF16 Triton scorer for them.
        self._indexer_fp8 = (get_sm_version() == 90 or is_sm_100f()) and os.environ.get(
            "TRTLLM_GLM_INDEXER_BF16", "0"
        ) != "1"

    @classmethod
    def support_fused_rope(cls) -> bool:
        # Fully NoPE: there is no rotary embedding anywhere on this path.
        return False

    @classmethod
    def support_fused_qkv(cls) -> bool:
        # The model layer owns the low-rank q/kv projections and absorption.
        return False

    # -- metadata-derived cache state ----------------------------------------

    def _cache_state(self, metadata) -> _GlmKpoolCacheState:
        """Read slot-major pool views, prepared GLM tables and live TRTLLM lengths.

        kv_lens_cuda includes overlap corrections and MTP rewinds. Constructing this
        state uses views only, with no allocation, H2D copy or host synchronization.
        """
        if metadata is None:
            raise ValueError(
                "GlmKpoolSparseAttention requires the engine's prepared attention "
                "metadata (TrtllmAttentionMetadata); got None. The backend derives "
                "its cache pools, block tables, and visible lengths from it."
            )
        manager = metadata.kv_cache_manager
        if manager is None:
            raise ValueError(
                "glm_kpool metadata has no kv_cache_manager; the hybrid "
                "KVCacheManagerV2 owns the latent/indexer pools"
            )
        mamba_metadata = metadata.mamba_metadata
        assert isinstance(mamba_metadata, Glm5NextMamba2Metadata), (
            "glm_kpool requires Glm5NextMamba2Metadata"
        )
        latent = manager.get_latent_state_buffer(self.layer_idx)
        index = manager.get_index_state_buffer(self.layer_idx)
        if latent is None or index is None:
            raise ValueError(
                f"glm_kpool layer {self.layer_idx} has no latent/indexer pool on "
                "this manager; the layer schedule and the cache layout disagree"
            )
        latent = latent[:, :, 0, :]
        index = index[:, :, 0, :]
        tokens_per_block = int(manager.tokens_per_block)
        batch = int(metadata.seq_lens.shape[0])
        num_contexts = int(metadata.num_contexts)

        tables = mamba_metadata.glm_block_tables
        if tables is None:
            raise RuntimeError(
                "glm_kpool requires prepared glm_block_tables; call metadata.prepare() "
                "with Glm5NextMamba2Metadata before eager execution or CUDA graph capture"
            )
        kv_lens = metadata.kv_lens_cuda
        if kv_lens is None:
            raise ValueError("glm_kpool requires prepared metadata.kv_lens_cuda")
        return _GlmKpoolCacheState(
            latent_pool=latent,
            index_pool=index,
            block_tables=tables[:batch],
            kv_lens=kv_lens[:batch],
            tokens_per_block=tokens_per_block,
            num_contexts=num_contexts,
        )

    # -- paged cache path -----------------------------------------------------

    def append_paged_state(
        self,
        latent: torch.Tensor,
        packed: torch.Tensor,
        positions: torch.Tensor,
        metadata,
        *,
        request_ids: torch.Tensor | None = None,
    ) -> None:
        """Write latent rows and packed [k | gate] state into the paged cache.

        For packed context, positions and request_ids are [tokens], identifying each
        row's request. Otherwise positions is [generation_requests, tokens_per_request]
        and uses the generation slice of the prepared block tables.
        """
        state = self._cache_state(metadata)
        if request_ids is None:
            # Generation rows: one launch computes the slots and writes both pools.
            append_paged_state_rows(
                latent,
                packed,
                positions,
                state.block_tables[state.num_contexts :],
                state.latent_pool,
                state.index_pool,
                state.tokens_per_block,
                self.attn_layer_config.kv_scale_orig_quant,
            )
            return
        # Packed context rows of several requests: row i's page comes from
        # block table request_ids[i] (no [tokens, max_pages] gather).
        page_idx = torch.div(positions, state.tokens_per_block, rounding_mode="floor")
        offset = positions - page_idx * state.tokens_per_block
        page = state.block_tables[request_ids.long(), page_idx]
        if state.latent_pool.dtype == torch.float8_e4m3fn:
            quantized = (latent.float() * self.attn_layer_config.kv_scale_orig_quant).clamp(
                -448, 448
            )
            # PyTorch advanced indexing does not implement FP8 payloads. Index
            # their byte views, preserving the manager's coalesced page strides.
            state.latent_pool.view(torch.uint8)[page, offset] = quantized.to(
                torch.float8_e4m3fn
            ).view(torch.uint8)
        else:
            state.latent_pool[page, offset] = latent.to(state.latent_pool.dtype)
        # Only the [k | gate] columns; the pool-key slice is maintained by
        # update_pool_keys.
        packed_dim = self.sparse_params.packed_state_dim
        state.index_pool[page, offset, :packed_dim] = packed.to(state.index_pool.dtype)

    def _rows(
        self,
        state: _GlmKpoolCacheState,
        request_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Select generation tables, or all tables for per-row request IDs.

        Rows with request_ids (packed context, or verification rows given their
        tables' batch rows) index all tables and supply each query's visible
        length; single-token decode rows use the generation tables and live lengths.
        """
        if request_ids is not None:
            return state.block_tables, None
        gen = slice(state.num_contexts, None)
        return state.block_tables[gen], state.kv_lens[gen]

    def update_pool_keys(
        self,
        positions: torch.Tensor,
        ape: torch.Tensor,
        metadata,
        *,
        request_ids: torch.Tensor | None = None,
    ) -> None:
        """Refresh the pool containing each position using compression APE.

        positions is [rows]; ape is [kpool, head_dim]. Generation has one position per
        request, or [requests, T] consecutive draft positions (applied as T ordered
        updates). For packed context, request_ids maps each row to a request and only
        pool-final positions are supplied, avoiding concurrent writes to one pool.
        """
        state = self._cache_state(metadata)
        tables, _ = self._rows(state, request_ids=request_ids)
        kpool_update(
            state.index_pool,
            tables,
            positions,
            ape,
            state.tokens_per_block,
            head_dim=self.sparse_params.index_head_dim,
            kpool=self.sparse_params.index_kpool,
            request_ids=request_ids,
        )

    def plan_context_scores(
        self, metadata, spans: Sequence[tuple[int, int]]
    ) -> list[tuple[int, int, int, int, int]]:
        """Split packed context scoring into calls within ``_CONTEXT_SCORE_ELEMENTS``.

        spans lists ``(rows, visible bound)`` of each context request in packed
        order. Each returned ``(row_start, row_end, table_start, table_end,
        max_kv_len)`` scores rows ``row_start:row_end`` against context tables
        ``table_start:table_end``. Consecutive requests share a call while it
        fits; a request that does not fit alone is split by rows. Costs count
        only the transients that grow with the visible pools.
        """
        state = self._cache_state(metadata)
        kpool = self.sparse_params.index_kpool
        budget = self._CONTEXT_SCORE_ELEMENTS
        # The BF16 scorer writes every pool column of the configured capacity.
        capacity_pools = -(-state.block_tables.shape[1] * state.tokens_per_block // kpool)

        def cost(rows: int, tables: int, pools: int) -> int:
            return self._context_score_cost(
                rows,
                tables,
                pools,
                fp8=self._indexer_fp8,
                head_dim=self.sparse_params.index_head_dim,
                capacity_pools=capacity_pools,
            )

        calls: list[tuple[int, int, int, int, int]] = []
        group: list[int] | None = None  # [row_start, rows, table_start, tables, max visible]
        row_start = 0
        for table, (rows, visible) in enumerate(spans):
            if group is not None:
                merged = max(group[4], visible)
                if cost(group[1] + rows, group[3] + 1, merged // kpool) <= budget:
                    group[1] += rows
                    group[3] += 1
                    group[4] = merged
                    row_start += rows
                    continue
                calls.append(
                    (group[0], group[0] + group[1], group[2], group[2] + group[3], group[4])
                )
                group = None
            if cost(rows, 1, visible // kpool) <= budget:
                group = [row_start, rows, table, 1, visible]
            else:
                fixed = cost(0, 1, visible // kpool)
                tile = max(1, (budget - fixed) // max(1, cost(1, 1, visible // kpool) - fixed))
                for start in range(row_start, row_start + rows, tile):
                    end = min(start + tile, row_start + rows)
                    calls.append((start, end, table, table + 1, visible))
            row_start += rows
        if group is not None:
            calls.append((group[0], group[0] + group[1], group[2], group[2] + group[3], group[4]))
        return calls

    def score_pools(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        metadata,
        *,
        q_scale: float,
        w_scale: float,
        kv_lens: torch.Tensor | None = None,
        rows_per_request: int = 1,
        request_ids: torch.Tensor | None = None,
        max_kv_len: int | None = None,
        table_range: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Score complete pools into FP32 [rows, pool_capacity].

        q is [rows, heads, head_dim], weights is [rows, heads]. Packed context and
        verification (rows_per_request rows per request) use request_ids and
        per-query kv_lens. Single-token decode uses live metadata lengths.
        Incomplete/invisible pools receive the FP32 minimum before top-k. Eager
        callers that know a host bound on the visible lengths pass max_kv_len so
        only reachable pools are scored; columns past it are left unwritten and
        the top-k must scan only each row's complete pools. Packed context rows
        with such a bound use the FP8 scorer on SM90 and SM100-family GPUs, whose result
        may be a strided view. table_range, from :meth:`plan_context_scores`,
        names the context tables those rows' request_ids fall in.
        """
        if rows_per_request > 1 and request_ids is None:
            raise ValueError("glm_kpool verification rows need request_ids")
        state = self._cache_state(metadata)
        tables, gen_lens = self._rows(state, request_ids)
        capacity = state.block_tables.shape[1] * state.tokens_per_block
        kpool = self.sparse_params.index_kpool
        packed_context = request_ids is not None and rows_per_request == 1
        if self._indexer_fp8 and packed_context and max_kv_len is not None:
            # Packed context rows only reference the context requests' tables.
            first, last = (0, state.num_contexts) if table_range is None else table_range
            scores = kpool_score_fp8(
                q,
                weights,
                state.index_pool,
                tables[first:last],
                kv_lens,
                state.tokens_per_block,
                head_dim=self.sparse_params.index_head_dim,
                kpool=kpool,
                q_scale=q_scale,
                w_scale=w_scale,
                request_ids=request_ids - first if first else request_ids,
                max_kv_len=max_kv_len,
            )
            if scores is not None:
                return scores
        return kpool_score(
            q,
            weights,
            state.index_pool,
            tables,
            gen_lens if kv_lens is None else kv_lens,
            state.tokens_per_block,
            num_pools_max=(capacity + kpool - 1) // kpool,
            head_dim=self.sparse_params.index_head_dim,
            kpool=self.sparse_params.index_kpool,
            q_scale=q_scale,
            w_scale=w_scale,
            # bf16 x bf16 products are exact in fp32, so the bf16 tensor-core
            # dot is an fp32 accumulation of exact products, like tf32 on the
            # widened operands (measured: identical selections).
            precision="bf16",
            # Packed context rows share their request's block table, so a program
            # gathers each pool-key block once for 16 rows. Verification batches
            # are small; one row per program keeps more programs in flight.
            rows_per_program=16 if request_ids is not None and rows_per_request == 1 else 1,
            request_ids=request_ids,
            max_kv_len=max_kv_len,
        )

    def expand_selection(
        self,
        selected: torch.Tensor,
        metadata,
        *,
        kv_lens: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Selected pools ``[N, select_k]`` -> latent row ids for the kernel.

        Expands each valid pool into its members, appends the always-visible
        tail, pads with ``-1`` to the kernel's aligned top-k width
        and translates positions to latent-cache row ids in one kernel. Same
        row addressing as :meth:`score_pools`.
        """
        state = self._cache_state(metadata)
        tables, gen_lens = self._rows(state, request_ids)
        _, base_row, rows_per_slot = latent_pool_rows(state.latent_pool)
        return kpool_expand(
            selected,
            gen_lens if kv_lens is None else kv_lens,
            tables,
            state.tokens_per_block,
            base_row=base_row,
            rows_per_slot=rows_per_slot,
            kpool=self.sparse_params.index_kpool,
            out_width=self._kernel_output_width,
            request_ids=request_ids,
        )

    # -- sparse core ----------------------------------------------------------

    def create_output(
        self,
        q: torch.Tensor,
        *,
        is_quantize_output: bool,
        metadata=None,
        attention_mask=None,
        is_gen_only: bool = False,
        **kwargs,
    ) -> list[torch.Tensor]:
        """Allocate [tokens, num_heads * kv_lora_rank] for absorbed attention.

        Both phases emit latent-width outputs; the model applies the V projection.
        Quantized outputs are unsupported.
        """
        del metadata, attention_mask, is_gen_only, kwargs
        if is_quantize_output:
            raise ValueError(
                "glm_kpool produces a bf16 latent-space output; quantized "
                "attention output (out_scale/output_sf) is not supported"
            )
        return [
            q.new_empty(
                (q.shape[0], self.num_heads * self.attn_layer_config.kv_lora_rank), dtype=q.dtype
            )
        ]

    def _dispatch_sparse_core(
        self,
        q_latent: torch.Tensor,
        kv_rows: torch.Tensor,
        topk_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Pad the index rows to the kernel's tiles and run the sparse kernel.

        ``q_latent`` is ``[T, H, kv_lora]``, ``kv_rows`` is ``[N, 1,
        kv_lora]``, ``topk_rows`` is int32 ``[T, width]`` with
        :data:`INDEX_SENTINEL` invalid slots. Returns the kernel's latent-space
        output ``[T, H, kv_lora]``; :meth:`_finalize_output` flattens it to the
        base-contract shape at the ``forward`` boundary.
        """
        if get_sm_version() in (120, 121):
            return self._dispatch_sparse_core_sm120(q_latent, kv_rows, topk_rows)
        if kv_rows.dtype == torch.float8_e4m3fn:
            # Like DeepSeek-V4's BF16 context adapter, dequantize only selected
            # rows and reuse FlashMLA. Chunk query rows so prefill never stages
            # the full cache or a [max_num_tokens, topk, latent_dim] allocation.
            output = torch.empty_like(q_latent)
            for start in range(0, q_latent.shape[0], self._FP8_QUERY_CHUNK_SIZE):
                stop = min(start + self._FP8_QUERY_CHUNK_SIZE, q_latent.shape[0])
                indices = topk_rows[start:stop]
                selected, local_indices = gather_fp8_kv_rows(
                    kv_rows, indices, self.attn_layer_config.kv_scale_quant_orig
                )
                output[start:stop] = self._dispatch_sparse_core(
                    q_latent[start:stop], selected, local_indices
                )
            return output
        pad = (-topk_rows.shape[-1]) % self._kernel_topk_align
        if pad:
            topk_rows = torch.nn.functional.pad(topk_rows, (0, pad), value=INDEX_SENTINEL)
        local_heads = q_latent.shape[1]
        kernel_heads = next((h for h in self._KERNEL_HEAD_COUNTS if h >= local_heads), None)
        if kernel_heads is None:
            raise ValueError(
                f"glm_kpool: {local_heads} query heads exceed every FlashMLA "
                f"sparse-kernel instantiation {self._KERNEL_HEAD_COUNTS}"
            )
        if kernel_heads != local_heads:
            # Zero-filled query lanes; per-head attention keeps them inert and
            # the slice below discards their outputs (DSA's TP-head padding).
            q_padded = q_latent.new_zeros((q_latent.shape[0], kernel_heads, q_latent.shape[2]))
            q_padded[:, :local_heads, :] = q_latent
            q_latent = q_padded
        if flash_mla_sparse_fwd is None:
            raise RuntimeError("glm_kpool sparse attention requires FlashMLA in this build")
        num_tokens, width = q_latent.shape[0], topk_rows.shape[-1]
        if (
            self._split_topk
            and num_tokens <= self._SM90_SPLIT_TOPK_MAX_TOKENS
            and width > self._kernel_topk_align
        ):
            return self._split_topk_sparse(
                q_latent, kv_rows, topk_rows, width // self._kernel_topk_align, local_heads
            )
        out, _, _ = flash_mla_sparse_fwd(
            q_latent,
            kv_rows,
            topk_rows.unsqueeze(1),
            self.softmax_scale,
            self.attn_layer_config.kv_lora_rank,
        )
        if kernel_heads != local_heads:
            # Strided view over the real heads; the model's absorbed V bmm
            # consumes strided batches, so no copy of [T, H, kv_lora] here.
            out = out[:, :local_heads, :]
        return out

    def _dispatch_sparse_core_sm120(
        self,
        q_latent: torch.Tensor,
        kv_rows: torch.Tensor,
        topk_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Run FlashInfer's GLM53_NOPE sparse MLA; same contract as :meth:`_dispatch_sparse_core`.

        The kernel reads 528-byte FP8 rows with inline group scales, so each
        query chunk's selected rows are packed from the per-tensor-scaled FP8
        cache (:func:`pack_glm53_kv_rows`) and addressed by local row ids.
        """
        if kv_rows.dtype != torch.float8_e4m3fn:
            raise NotImplementedError(
                "glm_kpool on SM120/SM121 runs FlashInfer's FP8 sparse MLA and needs an "
                f"FP8 latent cache (kv_cache_config.dtype='fp8'); got {kv_rows.dtype}"
            )
        pad = (-topk_rows.shape[-1]) % self._KERNEL_TOPK_ALIGN
        if pad:
            topk_rows = torch.nn.functional.pad(topk_rows, (0, pad), value=INDEX_SENTINEL)
        num_tokens, local_heads, dim = q_latent.shape
        kernel_heads = next((h for h in self._SM120_KERNEL_HEAD_COUNTS if h >= local_heads), None)
        if kernel_heads is None:
            raise ValueError(
                f"glm_kpool: {local_heads} query heads exceed every FlashInfer SM120 "
                f"sparse-kernel instantiation {self._SM120_KERNEL_HEAD_COUNTS}"
            )
        if kernel_heads != local_heads:
            q_padded = q_latent.new_zeros((num_tokens, kernel_heads, dim))
            q_padded[:, :local_heads, :] = q_latent
            q_latent = q_padded
        else:
            q_latent = q_latent.contiguous()
        output = q_latent.new_empty((num_tokens, kernel_heads, self.attn_layer_config.kv_lora_rank))
        num_splits = ceil_div(topk_rows.shape[-1], SPARSE_MLA_SPLIT_KV_TILE)
        for start in range(0, num_tokens, self._FP8_QUERY_CHUNK_SIZE):
            stop = min(start + self._FP8_QUERY_CHUNK_SIZE, num_tokens)
            pages, local_indices = pack_glm53_kv_rows(
                kv_rows, topk_rows[start:stop], self.attn_layer_config.kv_scale_quant_orig
            )
            out_lse = torch.empty(
                (stop - start, kernel_heads), dtype=torch.float32, device=q_latent.device
            )
            mid_out, mid_lse = allocate_sparse_mla_split_workspace(
                num_tokens=stop - start,
                num_heads=kernel_heads,
                num_splits=num_splits,
                value_dim=self.attn_layer_config.kv_lora_rank,
                device=q_latent.device,
            )
            get_sparse_mla_op()(
                q_latent[start:stop],
                pages,
                local_indices,
                output[start:stop],
                out_lse,
                self.softmax_scale,
                d_v=self.attn_layer_config.kv_lora_rank,
                kv_scale_format="arbitrary_fp32",
                mid_out=mid_out,
                mid_lse=mid_lse,
            )
        if kernel_heads != local_heads:
            output = output[:, :local_heads, :]
        return output

    def _split_topk_sparse(
        self,
        q_latent: torch.Tensor,
        kv_rows: torch.Tensor,
        topk_rows: torch.Tensor,
        splits: int,
        local_heads: int,
    ) -> torch.Tensor:
        """Sparse attention over ``splits`` equal top-k chunks, merged by LSE.

        Each (token, chunk) pair is one kernel row, so the call spreads over
        ``splits`` times as many CTAs; returns ``[T, local_heads, kv_lora]``.
        """
        num_tokens, heads, dim = q_latent.shape
        chunk = topk_rows.shape[-1] // splits
        q_rep = q_latent.unsqueeze(1).expand(num_tokens, splits, heads, dim)
        out, _, lse = flash_mla_sparse_fwd(
            q_rep.reshape(num_tokens * splits, heads, dim),
            kv_rows,
            topk_rows.view(num_tokens * splits, 1, chunk),
            self.softmax_scale,
            self.attn_layer_config.kv_lora_rank,
        )
        return merge_split_attention(out, lse, num_tokens, splits, local_heads)

    def _finalize_output(
        self, out_latent: torch.Tensor, output: torch.Tensor | None
    ) -> torch.Tensor:
        """Flatten to [tokens, num_heads * kv_lora_rank], filling output when supplied.

        Without a caller-owned buffer, flattening the contiguous head/feature axes
        preserves the view even when token strides include padded query heads.
        """
        if output is None:
            # The real heads remain contiguous within each token even when
            # the token stride includes padded heads. Flattening these two
            # axes keeps a view and preserves the backend's 2-D contract.
            return out_latent.flatten(1)
        output.copy_(out_latent.reshape(out_latent.shape[0], -1))
        return output

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run sparse attention against paged latent rows.

        Args:
            q: Absorbed queries [tokens, num_heads, kv_lora_rank], or the flattened
                [tokens, num_heads * kv_lora_rank] view.
            k: Must be None; KV rows come from the prepared cache metadata.
            v: Must be None; latent rows serve as both K and V.
            metadata: Prepared TRTLLM metadata with Glm5NextMamba2Metadata tables.
            forward_args: Must provide topk_rows (int32 [tokens, width], -1 invalid)
                and a context_only or generation_only phase. An optional flat output
                buffer is validated and filled in place. Quantized outputs are unsupported.
            **kwargs: Legacy argument carrier, merged by the shared base contract.

        Returns:
            Latent output [tokens, num_heads * kv_lora_rank].
        """
        forward_args = merge_attention_forward_args(forward_args, kwargs)
        sparse_args = forward_args.sparse_backend_args
        assert isinstance(sparse_args, GlmKpoolBackendForwardArgs), (
            "glm_kpool requires GlmKpoolBackendForwardArgs"
        )
        topk_rows = sparse_args.topk_rows
        if topk_rows is None:
            raise ValueError(
                "glm_kpool requires pool-expanded selection in sparse_backend_args.topk_rows"
            )
        if sparse_args.topk_indices is not None:
            raise ValueError("glm_kpool accepts topk_rows, not request-local topk_indices")
        if k is not None:
            raise ValueError("glm_kpool reads paged latent rows from metadata; k must be None")
        if v is not None:
            raise ValueError("glm_kpool consumes latent rows as both K and V; v must be None")
        if q.dim() == 2:
            q = q.view(q.shape[0], self.num_heads, self.head_dim)

        if (
            forward_args.out_scale is not None
            or forward_args.out_scale_sf is not None
            or forward_args.output_sf is not None
        ):
            raise ValueError(
                "glm_kpool does not support quantized attention output "
                "(out_scale/out_scale_sf/output_sf); it returns the bf16 "
                "latent-space output the model layer projects"
            )
        output = forward_args.output
        if output is not None:
            expected_shape = (q.shape[0], self.num_heads * self.attn_layer_config.kv_lora_rank)
            if (
                tuple(output.shape) != expected_shape
                or output.dtype != q.dtype
                or output.device != q.device
            ):
                raise ValueError(
                    f"glm_kpool forward_args.output must be a {expected_shape} "
                    f"tensor of dtype {q.dtype} on {q.device}; got shape "
                    f"{tuple(output.shape)}, dtype {output.dtype}, device "
                    f"{output.device}"
                )

        input_type = forward_args.attention_input_type
        if input_type not in (
            AttentionInputType.context_only,
            AttentionInputType.generation_only,
        ):
            raise ValueError(f"glm_kpool forward is phase-explicit, got {input_type!r}")
        state = self._cache_state(metadata)
        kv_rows, _, _ = latent_pool_rows(state.latent_pool)
        num_query_tokens, num_query_heads, head_dim = q.shape
        num_cache_rows = kv_rows.shape[0]
        native_fp8 = kv_rows.dtype == torch.float8_e4m3fn and num_query_heads in (16, 32, 64)
        native_supported = (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and (native_fp8 or (kv_rows.dtype == torch.bfloat16 and num_query_heads == 16))
            and head_dim == 512
            and num_cache_rows % 32 == 0
            and get_sm_version() in (100, 103)
        )
        if native_supported:
            # Reserve shared scratch and per-layer counters during prefill/profiling.
            # Deferring this allocation to decode would miss it in KV-cache sizing.
            self._native_decode.prepare_workspace(
                q,
                metadata,
                max_query_rows=max(metadata.max_num_tokens, num_query_tokens) if native_fp8 else 8,
                query_dtype=kv_rows.dtype,
            )
        if (
            native_supported
            and num_query_tokens > 0
            and (
                native_fp8
                or (input_type == AttentionInputType.generation_only and num_query_tokens <= 8)
            )
        ):
            if (
                native_fp8
                and self._native_bmm1_scale is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                self._native_bmm1_scale = (
                    float(self.attn_layer_config.kv_scale_quant_orig) * self.softmax_scale
                )
            out = self._native_decode(
                q,
                kv_rows,
                topk_rows,
                self.softmax_scale,
                metadata,
                kv_scale=self.attn_layer_config.kv_scale_quant_orig if native_fp8 else 1.0,
                bmm1_scale=self._native_bmm1_scale if native_fp8 else None,
            )
        else:
            out = self._dispatch_sparse_core(q, kv_rows, topk_rows)
        return self._finalize_output(out, output)
