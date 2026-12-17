# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MSA-backed MiniMax-M3 sparse attention on the TrtllmAttention stack.

  * MiniMaxM31MsaSparseAttention subclasses TrtllmAttention and reuses its
    inherited forward, overriding only the sparse hooks and owning an
    MsaIndexer.
  * The main attention runs through the registered MsaPrefillFmha for context
    rows and MsaDecodeFmha for generation rows.
  * The indexer calls fmha_sm100 directly to produce the per-query selected
    block indices, which the model layer threads through
    forward_args.sparse_backend_args.
  * MiniMaxM31MsaSparseAttentionMetadata subclasses TrtllmAttentionMetadata and
    stores its per-forward MSA tensors in CUDA-graph-stable buffers.
    The buffers are allocated once in __post_init__ via
    get_empty(capture_graph=...), and prepare() copies the per-step values
    into them. The standard CUDAGraphRunner clones one metadata per graph
    batch size (create_cuda_graph_metadata), so no per-batch-size cache is
    needed here.
  * With Eagle3 a decode row has 1 + draft_len query tokens. Slots and
    valid-block counts are per token, and the decode kernels take that uniform
    query length from msa_decode_span. on_update_kv_lens re-derives the
    per-request lengths, the slots and the counts after the overlap scheduler
    corrects kv_lens on device.

The classes subclass TrtllmAttention and TrtllmAttentionMetadata, imported at
module scope. That is cycle-free only because the dependency runs one way: the
two FMHA libraries reach the kernels through ...minimax_m3.kernels and never
load this module, so trtllm's import chain does not come back here.
"""

from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass
from typing import Callable, ClassVar, NamedTuple, Optional, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import (
    MiniMaxM3SparseConfig,
    MiniMaxM3SparseMetadataParams,
    build_paged_kv_slot_mapping,
    write_kv_slots,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.trtllm_gen_dense_decode import (
    dense_decode_unsupported_reason,
    uniform_subpages_per_slot,
    write_subpage_block_table,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
    MiniMaxM3MsaSparseAttention as _StockMsaAttention,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
    MiniMaxM3MsaSparseAttentionMetadata as _StockMsaMetadata,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.pyexecutor import h2d_cache, step_inputs
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_if_changed, copy_h2d_pool_shared
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy
from tensorrt_llm._utils import maybe_pin_memory, mpi_rank
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

from .kernels.msa_utils import (
    MSA_REQUIRED_HEAD_DIM,
    MSA_REQUIRED_TOPK,
    build_kv_page_indices,
    per_token_valid_blocks,
    require_msa_module,
)
from .msa_decode import M31MsaDecodeFmha
from .msa_indexer import (
    MsaIndexer,
    PrefillProxyRule,
    cutedsl_score_runner,
    prefill_context_scorer_accepts,
    proxy_plan_kwargs,
    segmented_proxy_plan,
)
from .msa_prefill import M31MsaPrefillFmha

# NVFP4_STEP_CACHE (NVFP4 index-K): run_indexer builds the NVFP4 compact page tables once per step, not per
# layer.
_NVFP4_STEP_CACHE_OFF = os.environ.get("TRTLLM_M31_DISABLE_NVFP4_STEP_CACHE", "0") == "1"
# MIX_NVFP4_READER (not bitwise): on a mixed step with an NVFP4 index-K cache the generation rows
# are scored from the NVFP4 pages by the Q8KV4 decode reader (the one every pure-decode step uses: exact FP16
# dequant) instead of the FP8 scorer on the step's gathered E4M3 copy, so only the context rows' pages are gathered
# Kill switch: TRTLLM_M31_DISABLE_MIX_NVFP4_READER=1.
_MIX_NVFP4_READER = os.environ.get("TRTLLM_M31_DISABLE_MIX_NVFP4_READER", "0") != "1"
# MSA_LAZY_DENSE_PLAN (exact): prepare() stores the dense-layer GQA plan as a thunk that its first reader (a dense,
# non-sparse layer: fmha/msa_prefill.py) builds, with the same arguments in the same step; an all-sparse model
# (MiniMax-M3.1) never builds it, which drops one plan_kernel and its host work per prefill step. Kill switch:
# TRTLLM_M31_DISABLE_MSA_LAZY_DENSE_PLAN=1 (built eagerly in prepare(), as before).
_LAZY_DENSE_PLAN = os.environ.get("TRTLLM_M31_DISABLE_MSA_LAZY_DENSE_PLAN", "0") != "1"
# MSA_LAZY_PROXY_PLAN (exact): while a model's prefill context scorer is armed (msa_indexer.arm_prefill_context_scorer),
# a pure-prefill step whose host lengths it accepts has its indexer proxy plan (and its oracle / segmented variants)
# built by the same calls on the first read of it in the step, at most once; a step every layer's scorer takes builds
# none. A step it declines on its lengths is planned in prepare(), as before; a layer that declines for another reason
# reads the plan and pays it in the forward. Kill switch: TRTLLM_M31_DISABLE_MSA_LAZY_PROXY_PLAN=1 (built eagerly, as
# before).
_LAZY_PROXY_PLAN = os.environ.get("TRTLLM_M31_DISABLE_MSA_LAZY_PROXY_PLAN", "0") != "1"


_MIX_NVFP4_READER_LOGGED = False
_DECODE_NVFP4_READER_LOGGED = False


def _log_decode_reader_taken(rows: int, query_len: int) -> None:
    """Report the first pure-decode NVFP4 reader call in each rank process (warmup runs it before any capture)."""
    global _DECODE_NVFP4_READER_LOGGED
    if not _DECODE_NVFP4_READER_LOGGED:
        _DECODE_NVFP4_READER_LOGGED = True
        print(
            f"[M31 DECR] taken rank={mpi_rank()} rows={rows} query_len={query_len}",
            file=sys.stderr,
            flush=True,
        )


def _log_mix_reader_taken(ctx_rows: int, gen_rows: int, query_len: int) -> None:
    """Report the first executed mixed-step reader call in each rank process."""
    global _MIX_NVFP4_READER_LOGGED
    if not _MIX_NVFP4_READER_LOGGED:
        _MIX_NVFP4_READER_LOGGED = True
        print(
            f"[M31 MIXR] taken rank={mpi_rank()} ctx_reqs={ctx_rows} "
            f"gen_rows={gen_rows} query_len={query_len}",
            file=sys.stderr,
            flush=True,
        )


def _cache_device(meta) -> torch.device:
    """Device hosting the paged KV buffers, else the current CUDA device.

    A manager's pool never changes device, so the answer is kept on the
    metadata per manager instead of fetching a layer buffer every call.
    """
    kv_cache_manager = meta.kv_cache_manager
    if kv_cache_manager is not None:
        cached = meta._msa_cache_device
        if cached is not None and cached[0] is kv_cache_manager:
            return cached[1]
        try:
            device = kv_cache_manager.get_buffers(0).device
        except (AttributeError, IndexError, KeyError):
            # A manager that exposes no layer-0 buffer, as in a focused test.
            pass
        else:
            meta._msa_cache_device = (kv_cache_manager, device)
            return device
    return torch.device(f"cuda:{torch.cuda.current_device()}")


def _worst_case_proxy_max_k_tiles(
    fmha_sm100,
    *,
    num_index_heads: int,
    kv_cache_manager,
    max_batch: int,
) -> int:
    """Return max_k_tiles for a proxy plan at the manager's max KV length."""
    page_size = int(kv_cache_manager.tokens_per_block)
    max_kv_len = int(kv_cache_manager.max_blocks_per_seq) * page_size
    qo_lens = torch.ones(max_batch, dtype=torch.int32)
    kv_lens = torch.full((max_batch,), max_kv_len, dtype=torch.int32)
    qo_offset = kv_lens - qo_lens
    proxy_plan = fmha_sm100.fmha_sm100_plan(
        qo_lens,
        kv_lens,
        num_index_heads,
        num_kv_heads=1,
        qo_offset=qo_offset,
        page_size=page_size,
        output_maxscore=True,
        num_kv_splits=1,
        causal=True,
    )
    return int(proxy_plan[3]["max_k_tiles"])


def _host_prefix_sum(lens_cpu: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[0, cumsum(lens)...] as a pinned host tensor of ``dtype``."""
    sums = torch.cumsum(lens_cpu.to(torch.int64), 0)
    return maybe_pin_memory(torch.cat([sums.new_zeros(1), sums]).to(dtype))


# Kill switches.
# SUBPAGE_IN_GRAPH: the sub-page block table is expanded from msa_block_table on the device inside the forward, once,
# by the first dense layer that reads it (msa_subpage_rows), so the block table can join the step-input pack and the
# step boundary issues no expansion; False expands it in prepare() after an unpacked block-table upload, as before.
SUBPAGE_IN_GRAPH = True
# SKIP_UNCHANGED_BLOCK_TABLE: msa_block_table takes the H2D skip cache. Its only writer is prepare() through that cache
# (the device and every captured graph only read it), so the shadow describes the device rows; False always uploads it.
SKIP_UNCHANGED_BLOCK_TABLE = True
# TAIL_FILL_IN_FORWARD: prepare() records where msa_out_cache_loc's live slots end and the forward invalidates the rest
# (on_update_kv_lens, which opens every forward, so a captured forward fills its own tail at each replay) instead of an
# eager fill between the decode graphs; False fills it in prepare() as before.
TAIL_FILL_IN_FORWARD = True


def _fill_unused_slots(buf: torch.Tensor, start: int) -> None:
    """buf[start:] = -1 after a write of the live slots buf[:start] (see h2d_cache.fill_tail_pool_shared)."""
    h2d_cache.fill_tail_pool_shared(buf, start, -1)


class MsaDecodeSpan(NamedTuple):
    """Generation rows served by MiniMax-M3's dedicated decode kernels.

    A named carrier for the pair each of them indexes by, in the style of
    PagedKvSlotMapping in common.py. See msa_decode_span.
    """

    # First generation row, which is also the step's context row count.
    row_first: int
    # Uniform query token count per generation request.
    query_len: int


@dataclass(init=False)
class MiniMaxM31MsaSparseAttentionMetadata(_StockMsaMetadata):
    """TrtllmAttentionMetadata for MiniMax-M3 MSA sparse layers.

    A step is prepared for a fixed division of labour: its context rows run on
    fmha_sm100 through MsaPrefillFmha, and its generation rows on MiniMax-M3's
    dedicated decode kernels through MsaDecodeFmha. msa_decode_span says where
    the second range begins. Neither library chooses, so the staging below is
    unambiguous.

    Tensors read inside the captured forward are CUDA-graph-stable: the
    cache slots (msa_out_cache_loc), page tables (msa_kv_indices,
    msa_block_table), lengths (msa_seq_lens_cuda) and proxy scratch
    (msa_max_score, msa_n_valid_blocks) are allocated once from the manager's
    worst-case geometry. All of those except msa_max_score are refreshed via
    copy_; the fmha_sm100 proxy pass writes msa_max_score directly (see
    msa_proxy_max_score_view).

    Length inputs to fmha_sm100_plan (msa_qo_lens_cpu, msa_kv_lens_cpu,
    msa_qo_offset_cpu) are host properties of the base seq_lens/kv_lens, read
    only while building plans in prepare() (outside capture), so they need no
    graph-stable storage. The plans themselves (msa_prefill_*_plan) cover the
    context rows alone, and a step carrying those is never captured, so they
    need none either.

    With Eagle3 a decode row has 1 + draft_len query tokens: the span's
    query_len is that count, slots and valid-block counts are per token, and
    the overlap scheduler corrects kv_lens on device after prepare(). The
    decode kernels read their lengths from msa_seq_lens_cuda, so
    on_update_kv_lens patches that buffer, the slots and the counts. The
    fmha_sm100 plans cover context rows only, whose lengths the correction
    never touches, so they need no patch.
    """

    # Graph-stable buffers; consumers slice to the live count at the call
    # site. Filled once the current step's cache write is prepared.
    msa_out_cache_loc: Optional[torch.Tensor] = None
    # Zero-copy pool views prepared outside Dynamo; PCG passes these explicitly
    # to its mutable producer instead of hiding writes behind runtime metadata.
    msa_layer_cache_tensors: Optional[
        dict[int, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]
    ] = None
    msa_kv_indices: Optional[torch.Tensor] = None
    msa_max_score: Optional[torch.Tensor] = None
    msa_n_valid_blocks: Optional[torch.Tensor] = None
    # Decode-step preparation the model opted into (RuntimeHooks.msa).
    msa_policy: MsaRuntimePolicy = MsaRuntimePolicy()
    # The target's prefill indexer proxy rule (MiniMaxM31MsaSparseAttention.with_prefill_proxy); None plans the plain
    # proxy pass.
    prefill_proxy_rule: ClassVar[Optional[PrefillProxyRule]] = None
    # Short-sequence steps (MsaRuntimePolicy.short_sequence_identity): every query token has at most topk valid
    # blocks, so the selection is the identity table [kv_heads, tokens, topk] = (i < n_valid ? i : -1), staged here
    # by prepare(). _msa_short_ok says whether this step staged it.
    msa_short_table: Optional[torch.Tensor] = None
    _msa_short_ok: bool = False
    # The same page table and lengths as msa_kv_indices / msa_kv_lens, in the
    # per-request 2-D form the decode kernels index directly
    # (block_table[request, block] and seq_lens[request]). fmha_sm100 instead
    # takes the flattened msa_kv_indices with the page count implied by its
    # plan, so both forms are staged rather than derived at the call site.
    msa_block_table: Optional[torch.Tensor] = None
    msa_seq_lens_cuda: Optional[torch.Tensor] = None
    msa_qo_lens_cuda: Optional[torch.Tensor] = None
    msa_cu_q_lens: Optional[torch.Tensor] = None
    msa_cu_kv_lens: Optional[torch.Tensor] = None
    # msa_block_table with each slot expanded into the K and V sub-pages the
    # trtllm-gen dense kernel indexes. _msa_subpages_per_slot is the expansion
    # factor, or 0 where the pool has no single one; see msa_subpage_rows.
    msa_subpage_block_table: Optional[torch.Tensor] = None
    _msa_subpages_per_slot: int = 0
    # SUBPAGE_IN_GRAPH: the rows prepare() staged for the forward to expand (0: none), and whether this forward did.
    _msa_subpage_rows: int = 0
    _msa_subpage_expanded: bool = False
    # DECODE_NVFP4_READER: (rows, tiles, workspace) of the Q8KV4 decode reader's history scheduler for this forward's
    # pure-decode rows (None: not built yet this forward); see msa_nvfp4_decode_workspace.
    _msa_nvfp4_decode_ws: Optional[Tuple[int, int, torch.Tensor]] = None
    # TAIL_FILL_IN_FORWARD: the first msa_out_cache_loc row past this step's live slots (None: prepare() filled it).
    _msa_tail_start: Optional[int] = None
    # Inputs for on_update_kv_lens: each query token's request row and offset
    # within the request, and the kv_lens prepare() staged (the upper bound the
    # correction is clamped to). The write slots are re-derived from
    # msa_block_table, so no per-token slot table is kept.
    msa_q_batch_row: Optional[torch.Tensor] = None
    msa_q_intra: Optional[torch.Tensor] = None
    msa_kv_lens_staged: Optional[torch.Tensor] = None
    # MsaRuntimePolicy.lazy_context_kv_update_inputs: the host inputs of the three buffers above, staged on the first
    # on_update_kv_lens of the step (None: staged, or nothing to stage).
    _msa_kv_update_inputs_pending: Optional[Tuple[torch.Tensor, torch.Tensor, int, int]] = None

    # _msa_buffers_ready gates the once-only device buffers;
    # _msa_fields_ready marks that the current step's buffers are populated.
    _msa_buffers_ready: bool = False
    _msa_fields_ready: bool = False
    # Sparse geometry the plans need.
    _msa_params: Optional[MiniMaxM3SparseMetadataParams] = None
    # This step's fmha_sm100 plans, plain tuples with no graph-stable buffers
    # because they cover the context rows alone and a step carrying those is
    # never captured. Built once per step in prepare() and reused by every
    # layer.
    _msa_prefill_proxy_plan: Optional[tuple] = None
    _msa_prefill_proxy_kv_indices: Optional[torch.Tensor] = None
    _msa_prefill_gqa_plan: Optional[tuple] = None
    _msa_prefill_dense_plan: Optional[tuple] = None
    # MSA_LAZY_DENSE_PLAN / MSA_LAZY_PROXY_PLAN: this step's deferred dense plan and proxy plans (None: built, or not
    # deferred). Each is a closure over the step's host lengths that returns the plan(s); the first read of a property
    # below runs it once. Reset by every prepare().
    _msa_prefill_dense_plan_thunk: Optional[Callable[[], Optional[tuple]]] = None
    _msa_prefill_proxy_plan_thunk: Optional[Callable[[], tuple]] = None
    # Per-token valid-block count for the prefill-side indexer proxy. It is
    # layer-invariant (a function of qo/kv lengths and page size), so it is
    # computed on the host and staged to the device once per step via a
    # non-blocking copy_, then reused by every sparse layer's indexer.
    # _msa_prefill_n_valid_buf is the persistent backing store for the view.
    _msa_prefill_n_valid_buf: Optional[torch.Tensor] = None
    _msa_prefill_n_valid_blocks: Optional[torch.Tensor] = None
    # Pure-prefill step where every query token has at most topk valid blocks: selection is the identity, so the
    # indexer returns this [total_q, topk] table (per KV head) instead of scoring (built once per step).
    _msa_prefill_identity: Optional[torch.Tensor] = None
    # (identity table, (batch, rows), k2q CSR worklist) the NVFP4 prefill built for it: the worklist is
    # layer-invariant for an identity selection, so the later layers of the step reuse it.
    _msa_identity_csr: Optional[tuple] = None
    # (geometry key, k2q row_ptr, k2q q_indices, schedule) the NVFP4 prefill builds its CSR worklist into. Sized by
    # the step geometry alone, so every layer, and every later step of the same geometry, reuses it.
    _msa_csr_workspace: Optional[tuple] = None
    # (geometry key, KV heads) of the inputs the NVFP4 prefill attention last validated; every layer of a step
    # shares them (see _nvfp4_sparse_attention_into).
    _msa_nvfp4_attn_validated: Optional[tuple] = None
    # (KV cache manager, device of its pool), see _cache_device.
    _msa_cache_device: Optional[tuple] = None
    # This step's per-request host lengths, staged by _stage_host_lengths.
    _msa_qo_lens_cpu: Optional[torch.Tensor] = None
    _msa_kv_lens_cpu: Optional[torch.Tensor] = None
    _msa_qo_offset_cpu: Optional[torch.Tensor] = None
    # Set once per step by _set_decode_span(), ahead of every other preparation
    # step; see msa_decode_span.
    _msa_decode_span: Optional[MsaDecodeSpan] = None
    # See msa_max_kv_len.
    _msa_max_kv_len: int = 0
    # See msa_worst_case_max_k_tiles.
    _msa_worst_case_max_k_tiles: int = 0
    # See msa_max_blocks_per_seq.
    _msa_max_blocks_per_seq: int = 0
    # True only with speculative decoding; otherwise on_update_kv_lens and its
    # staging are skipped and non-speculative steps run as before.
    _msa_kv_lens_dynamic: bool = False

    def __post_init__(self) -> None:
        super(_StockMsaMetadata, self).__post_init__()
        params = self.sparse_metadata_params
        self._msa_params = params if isinstance(params, MiniMaxM3SparseMetadataParams) else None
        self._create_msa_buffers()
        self._validate_decode_kernel_support()

    @property
    def msa_qo_lens_cpu(self) -> Optional[torch.Tensor]:
        """Per-request query length (host int32), from the base seq_lens."""
        return self._msa_qo_lens_cpu

    @property
    def msa_kv_lens_cpu(self) -> Optional[torch.Tensor]:
        """Per-request KV length, cached plus new tokens (host int32)."""
        return self._msa_kv_lens_cpu

    @property
    def msa_qo_offset_cpu(self) -> Optional[torch.Tensor]:
        """Per-request causal offset (kv_len - qo_len), the cached prefix length."""
        return self._msa_qo_offset_cpu

    def _stage_host_lengths(self) -> None:
        """Build this step's per-request host length tensors, once.

        Every planner and both FMHA libraries read these, several of them once
        per layer, and each build slices, casts to int32, and pins. Pinning is
        what lets the planners stage them with non-blocking copies instead of
        copying out of pageable memory, so it is worth paying for once a step.
        """

        def as_pinned_int32(lens: torch.Tensor) -> torch.Tensor:
            rows = lens[: self.num_seqs]
            return maybe_pin_memory(rows.to(torch.int32) if rows.dtype != torch.int32 else rows)

        seq_lens = self.seq_lens
        kv_lens = getattr(self, "kv_lens", None)
        # The host kv_lens carries num_extra_kv_tokens (speculative draft
        # slots); MSA needs the attended length, which is what kv_lens_cuda
        # holds. Every consumer below, msa_seq_lens_cuda included, inherits
        # the correction from here.
        params = self.kv_cache_params
        extra = int(params.num_extra_kv_tokens) if params is not None else 0
        if kv_lens is not None and extra:
            kv_lens = kv_lens - extra
        self._msa_qo_lens_cpu = None if seq_lens is None else as_pinned_int32(seq_lens)
        self._msa_kv_lens_cpu = (
            None if seq_lens is None or kv_lens is None else as_pinned_int32(kv_lens)
        )
        self._msa_qo_offset_cpu = (
            None
            if self._msa_kv_lens_cpu is None
            else maybe_pin_memory(self._msa_kv_lens_cpu - self._msa_qo_lens_cpu)
        )

    # The attention plans cover the context rows; the proxy plan covers
    # whatever rows the CuTe DSL scorer did not take. See _msa_attn_plan_rows
    # and _msa_proxy_plan_rows.
    @staticmethod
    def _first_plan_read(kill_switch: str) -> None:
        """A deferred plan builds on host lengths and runs a planner kernel, which a CUDA graph cannot replay."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MiniMax-M3 MSA: the first read of a deferred prefill plan happened under CUDA graph capture; "
                f"set {kill_switch}=1 to build it in prepare()"
            )

    def _ensure_proxy_plan(self) -> None:
        """MSA_LAZY_PROXY_PLAN: build this step's deferred proxy plan (the plan and its page table) on its first read,
        once."""
        thunk = self._msa_prefill_proxy_plan_thunk
        if thunk is None:
            return
        self._first_plan_read("TRTLLM_M31_DISABLE_MSA_LAZY_PROXY_PLAN")
        self._msa_prefill_proxy_plan_thunk = None
        self._msa_prefill_proxy_plan, self._msa_prefill_proxy_kv_indices = thunk()

    @property
    def msa_prefill_proxy_plan(self) -> Optional[tuple]:
        """Prebuilt indexer proxy plan for this step's fmha_sm100 rows."""
        self._ensure_proxy_plan()
        return self._msa_prefill_proxy_plan

    @property
    def msa_prefill_proxy_kv_indices(self) -> Optional[torch.Tensor]:
        """Flattened page table msa_prefill_proxy_plan reads; see segmented_proxy_plan."""
        self._ensure_proxy_plan()
        kv_indices = self._msa_prefill_proxy_kv_indices
        return self.msa_kv_indices if kv_indices is None else kv_indices

    @property
    def msa_prefill_gqa_plan(self) -> Optional[tuple]:
        """Prebuilt context-phase sparse GQA plan."""
        return self._msa_prefill_gqa_plan

    @property
    def msa_prefill_dense_plan(self) -> Optional[tuple]:
        """Context-phase dense GQA plan (MSA_LAZY_DENSE_PLAN: built on its first read in the step)."""
        thunk = self._msa_prefill_dense_plan_thunk
        if thunk is not None:
            self._first_plan_read("TRTLLM_M31_DISABLE_MSA_LAZY_DENSE_PLAN")
            self._msa_prefill_dense_plan_thunk = None
            self._msa_prefill_dense_plan = thunk()
            logger.info_once(
                "MSA_DENSE_PLAN_LAZY built: a dense layer read the prefill dense plan",
                key="msa_dense_plan_lazy_built",
            )
        return self._msa_prefill_dense_plan

    @property
    def msa_decode_span(self) -> Optional[MsaDecodeSpan]:
        """This step's generation rows, or None where it has none.

        A batch is ordered context-first, so the generation requests are the
        row suffix [row_first, num_seqs) and their query tokens the matching
        token suffix. Those rows run on MiniMax-M3's dedicated decode kernels,
        which address query tokens by the uniform per-request query_len; see
        _set_decode_span.
        """
        return self._msa_decode_span

    @property
    def msa_decode_query_len(self) -> Optional[int]:
        """Uniform per-request query length over this step's generation rows."""
        span = self._msa_decode_span
        return span.query_len if span is not None else None

    @property
    def msa_max_kv_len(self) -> int:
        """Staged max KV length over this step's generation rows.

        A scheduling upper bound for the decode kernels, taken over the
        generation rows alone so a long context request cannot inflate it.
        """
        return self._msa_max_kv_len

    @property
    def msa_max_blocks_per_seq(self) -> int:
        """The KV manager's max_blocks_per_seq (0 before the MSA buffers exist): no row has more candidate blocks.

        msa_worst_case_max_k_tiles rounds it up to a multiple of 128 for the proxy plan.
        """
        return self._msa_max_blocks_per_seq

    @property
    def msa_worst_case_max_k_tiles(self) -> int:
        """max_k_tiles of a proxy plan at the manager's worst-case KV length.

        The bound the proxy scratch was allocated against, so it is valid for
        any step and lets a step that skipped the proxy plan still shape its
        max_score view.
        """
        return self._msa_worst_case_max_k_tiles

    @property
    def msa_prefill_n_valid_blocks(self) -> Optional[torch.Tensor]:
        """Device int32 valid-block count for the fmha_sm100 proxy rows, or None
        where the step has none (a pure-decode step or a structural test)."""
        return self._msa_prefill_n_valid_blocks

    def msa_subpage_rows(self, row_first: int, row_last: int) -> Tuple[Optional[torch.Tensor], int]:
        """Staged sub-page block table for the given rows, with its factor.

        (None, 0) when the pool has no single sub-pages-per-slot factor, which
        leaves the caller to expand its own layer's table.
        """
        table = self.msa_subpage_block_table
        if table is None:
            return None, 0
        rows = self._msa_subpage_rows
        if rows > 0 and not self._msa_subpage_expanded:
            # Once per forward (on_update_kv_lens, which opens every forward, resets it), from the block table the
            # pack landed, over the rows prepare() staged; a captured forward records it once, so every replay
            # expands its own rows.
            write_subpage_block_table(
                self.msa_block_table[:rows], self._msa_subpages_per_slot, table[:rows]
            )
            self._msa_subpage_expanded = True
        return table[row_first:row_last], self._msa_subpages_per_slot

    def msa_nvfp4_decode_workspace(self, rows: int, tiles: int) -> torch.Tensor:
        """The Q8KV4 decode reader's history scheduler for the first ``rows`` requests at ``tiles`` score columns.

        Built once per forward (prepare() and on_update_kv_lens, which opens every forward, drop it) from the
        lengths the decode kernels read, so it follows their on-device correction; a captured forward records the
        build once, so every replay rebuilds it from its own lengths.
        """
        cached = self._msa_nvfp4_decode_ws
        if cached is None or cached[0] != rows or cached[1] != tiles:
            from .kernels import nvfp4_index_k

            cached = (
                rows,
                tiles,
                nvfp4_index_k.decode_history_workspace(
                    self.msa_seq_lens_cuda[:rows],
                    tiles,
                    nvfp4_index_k.request_split_grid(self.msa_seq_lens_cuda.device),
                ),
            )
            self._msa_nvfp4_decode_ws = cached
        return cached[2]

    def _msa_main_kv_is_fp8(self) -> bool:
        """Whether the main paged K/V cache is stored as FP8 E4M3.

        The GQA and dense plans must pass use_fp8_kvcache so the inline
        sparse-prefill path selects the FP8 AOT kernels. Mirrors the k_paged
        dtype check in run_msa_prefill_gqa.
        """
        kv_cache_manager = self.kv_cache_manager
        return kv_cache_manager is not None and kv_cache_manager.dtype in (
            DataType.FP8,
            DataType.NVFP4,
        )

    def _validate_decode_kernel_support(self) -> None:
        """Require the decode kernels to accept this run's cache geometry.

        The generation phase runs on them alone, so the geometry is settled
        once against the manager this metadata was built for. Doing it per step
        would only offer the choice of running the wrong kernel. It belongs
        here rather than in the attention's own validation because the manager,
        not the layer, fixes the page size, the index dtype and the sub-page
        pool.
        """
        params = self._msa_params
        kv_cache_manager = self.kv_cache_manager
        if params is None or kv_cache_manager is None:
            # No MSA geometry to check, as for a structural test's metadata.
            return
        page_size = int(kv_cache_manager.tokens_per_block)
        # 1 + draft_len query tokens per generation request under speculative
        # decoding, one otherwise; see msa_decode_span. The scorer tiles
        # num_index_heads * query tokens into one Q block, which bounds the
        # draft length it can verify.
        decode_query_len = self._msa_max_decode_query_len()
        num_index_heads = params.sharded_index_head_count(self.mapping)
        if not self._cutedsl_indexer_supported(
            num_index_heads=num_index_heads,
            page_size=page_size,
            decode_query_len=decode_query_len,
        ):
            raise RuntimeError(
                "The MiniMax-M3 CuTe DSL indexer scorer does not support this "
                f"configuration: {num_index_heads} index heads, page size "
                f"{page_size}, index dtype {self._msa_index_kv_dtype()}, up to "
                f"{decode_query_len} query tokens per generation request."
            )
        dense_unsupported = dense_decode_unsupported_reason(kv_cache_manager, MSA_REQUIRED_HEAD_DIM)
        if dense_unsupported is not None:
            raise RuntimeError(
                "The MiniMax-M3 dense layers run on the trtllm-gen decode kernel, "
                f"but {dense_unsupported}"
            )

    def _create_msa_buffers(self) -> None:
        """Allocate the CUDA-graph-stable MSA device buffers.

        Buffers come from the shared graph buffer pool so they are reserved
        under capture. Sizing follows the worst-case graph geometry:
        max_num_tokens for cache slots, max_num_sequences * max_blocks_per_seq
        for the page table, and worst-case max_k_tiles for proxy scratch.
        """
        kv_cache_manager = self.kv_cache_manager
        self._msa_buffers_ready = False
        if kv_cache_manager is None or not hasattr(kv_cache_manager, "get_index_k_buffer"):
            return
        self.msa_layer_cache_tensors = {
            layer_idx: (
                kv_cache_manager.get_buffers(layer_idx, kv_layout="HND"),
                self.msa_idx_k_cache(layer_idx),
                (
                    kv_cache_manager.get_block_scale_buffers(layer_idx, kv_layout="HND")
                    if kv_cache_manager.is_nvfp4_layer(layer_idx)
                    else None
                ),
            )
            for layer_idx in getattr(kv_cache_manager, "sparse_layer_ids", ())
            if layer_idx in kv_cache_manager.layer_offsets
        }
        capture_graph = self.is_cuda_graph
        buffers = self.cuda_graph_buffers
        max_num_sequences = int(self.max_num_sequences)
        max_blocks_per_seq = int(kv_cache_manager.max_blocks_per_seq)
        self._msa_max_blocks_per_seq = max_blocks_per_seq
        max_total_pages = max_num_sequences * max_blocks_per_seq
        max_num_tokens = int(self.max_num_tokens)

        self.msa_out_cache_loc = self.get_empty(
            buffers,
            (max_num_tokens,),
            cache_name="msa_out_cache_loc",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.msa_kv_indices = self.get_empty(
            buffers,
            (max_total_pages,),
            cache_name="msa_kv_indices",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.msa_block_table = self.get_empty(
            buffers,
            (max_num_sequences, max_blocks_per_seq),
            cache_name="msa_block_table",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.msa_seq_lens_cuda = self.get_empty(
            buffers,
            (max_num_sequences,),
            cache_name="msa_seq_lens_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        if getattr(kv_cache_manager, "dtype", None) == DataType.NVFP4:
            self.msa_qo_lens_cuda = self.get_empty(
                buffers,
                (max_num_sequences,),
                cache_name="msa_qo_lens_cuda",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self.msa_cu_q_lens = self.get_empty(
                buffers,
                (max_num_sequences + 1,),
                cache_name="msa_cu_q_lens",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self.msa_cu_kv_lens = self.get_empty(
                buffers,
                (max_num_sequences + 1,),
                cache_name="msa_cu_kv_lens",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
        # Resolved once here rather than per step: the factor is fixed by the
        # pool's layout for the life of the manager.
        self._msa_subpages_per_slot = uniform_subpages_per_slot(kv_cache_manager)
        if self._msa_subpages_per_slot > 0:
            self.msa_subpage_block_table = self.get_empty(
                buffers,
                (max_num_sequences, 2, max_blocks_per_seq),
                cache_name="msa_subpage_block_table",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
        # Inputs for on_update_kv_lens.
        self.msa_q_batch_row = self.get_empty(
            buffers,
            (max_num_tokens,),
            cache_name="msa_q_batch_row",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.msa_q_intra = self.get_empty(
            buffers,
            (max_num_tokens,),
            cache_name="msa_q_intra",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.msa_kv_lens_staged = self.get_empty(
            buffers,
            (max_num_sequences,),
            cache_name="msa_kv_lens_staged",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        # The proxy scratch needs the fmha_sm100 plan geometry. This metadata
        # exists only for the MSA backend, whose selection already required the
        # kernels, so a failed import here is a hard error rather than a reason
        # to skip allocation.
        params = self._msa_params
        if params is not None:
            fmha_sm100 = require_msa_module()
            max_k_tiles = _worst_case_proxy_max_k_tiles(
                fmha_sm100,
                num_index_heads=params.sharded_index_head_count(self.mapping),
                kv_cache_manager=kv_cache_manager,
                max_batch=max_num_sequences,
            )
            self._msa_worst_case_max_k_tiles = int(max_k_tiles)
            self._alloc_msa_proxy_scratch(
                num_index_heads=params.sharded_index_head_count(self.mapping),
                max_tokens=self._msa_max_decode_tokens(),
                max_k_tiles=max_k_tiles,
                capture_graph=capture_graph,
            )
        self._msa_buffers_ready = True

    def _msa_max_decode_query_len(self) -> int:
        """Worst-case query tokens per generation request: 1 + draft_len.

        The KV cache manager knows the speculative config when this metadata is
        built (__post_init__ runs before update_spec_dec_param), so it is the
        one source for both the up-front kernel validation and the scratch
        sizing. A run without speculative decoding reports 1.
        """
        draft_len = int(getattr(self.kv_cache_manager, "max_total_draft_tokens", 0) or 0)
        return 1 + max(0, draft_len)

    def _msa_max_decode_tokens(self) -> int:
        """Worst-case query tokens in one decode step: 1 + draft_len per row.

        Sizes the proxy scratch the CuTe DSL scorer writes one column per query
        token into, and the per-token valid-block buffer beside it. Capped at
        16384, which also keeps a whole-batch fmha_sm100 proxy plan under its
        65536 total_q * num_qo_heads limit with 4 index heads.
        """
        max_seqs = int(self.max_num_sequences)
        tokens = max_seqs * self._msa_max_decode_query_len()
        max_toks = int(self.max_num_tokens or 0)
        if max_toks > 0:
            tokens = min(tokens, max_toks)
        return max(max_seqs, min(tokens, 16384))

    def _alloc_msa_proxy_scratch(
        self,
        *,
        num_index_heads: int,
        max_tokens: int,
        max_k_tiles: int,
        capture_graph: bool,
    ) -> None:
        """Allocate the flat proxy max-score store and the valid-block scratch.

        Sized for the worst-case max_k_tiles and query-token count (more than
        the batch size under speculative verify), so one allocation serves every
        decode step. msa_proxy_max_score_view slices the per-step shape.
        """
        buffers = self.cuda_graph_buffers
        self.msa_max_score = self.get_empty(
            buffers,
            (num_index_heads * max_k_tiles * max_tokens,),
            cache_name="msa_max_score",
            dtype=torch.float32,
            capture_graph=capture_graph,
        )
        self.msa_n_valid_blocks = self.get_empty(
            buffers,
            (max_tokens,),
            cache_name="msa_n_valid_blocks",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )

    def _ensure_msa_decode_scratch_buffers(
        self,
        *,
        num_index_heads: int,
        max_batch: int,
        capture_graph: bool,
        required_max_k_tiles: int,
    ) -> None:
        """Ensure proxy scratch buffers exist and cover the current plan."""
        max_tokens = max(int(max_batch), self._msa_max_decode_tokens())
        required_numel = num_index_heads * required_max_k_tiles * max_tokens
        if self.msa_max_score is not None:
            if self.msa_max_score.numel() < required_numel:
                raise ValueError(
                    f"msa_max_score backing store ({self.msa_max_score.numel()} "
                    f"elements) is smaller than the decode plan needs "
                    f"({required_numel} = {num_index_heads} heads * "
                    f"{required_max_k_tiles} k-tiles * {max_tokens} tokens)."
                )
            return

        kv_cache_manager = self.kv_cache_manager
        if kv_cache_manager is None:
            return

        fmha_sm100 = require_msa_module()
        max_k_tiles = _worst_case_proxy_max_k_tiles(
            fmha_sm100,
            num_index_heads=num_index_heads,
            kv_cache_manager=kv_cache_manager,
            max_batch=max_batch,
        )
        if max_k_tiles < required_max_k_tiles:
            raise ValueError(
                f"Worst-case max_k_tiles ({max_k_tiles}) is less than the "
                f"decode plan ({required_max_k_tiles})."
            )
        self._msa_worst_case_max_k_tiles = int(max_k_tiles)
        self._alloc_msa_proxy_scratch(
            num_index_heads=num_index_heads,
            max_tokens=max_tokens,
            max_k_tiles=max_k_tiles,
            capture_graph=capture_graph,
        )

    def _ensure_prefill_n_valid_buffer(self, total_q: int, device: torch.device) -> torch.Tensor:
        """Return a persistent device int32 buffer for the valid-block count.

        A step carrying context rows is never CUDA-graph captured, so a plain
        device tensor, grown on demand and reused across steps, is sufficient.
        It is sized to the worst-case per-step query-token count.
        """
        buf = self._msa_prefill_n_valid_buf
        if buf is None or buf.numel() < total_q or buf.device != device:
            cap = max(int(total_q), int(getattr(self, "max_num_tokens", 0) or 0), 1)
            buf = torch.empty(cap, dtype=torch.int32, device=device)
            self._msa_prefill_n_valid_buf = buf
        return buf

    def _stage_msa_short_table(self, n_valid: torch.Tensor, params) -> None:
        """Stage the identity block table for short-sequence steps (see msa_short_table)."""
        self._msa_short_ok = False
        if (
            not self.msa_policy.short_sequence_identity
            or n_valid.numel() == 0
            or self.num_contexts > 0
        ):
            return
        topk = int(MSA_REQUIRED_TOPK)
        if int(n_valid.max()) > topk:
            return
        _, num_kv_heads = params.sharded_head_counts(self.mapping)
        total_q = int(n_valid.shape[0])
        max_tokens = max(int(self.max_num_sequences), self._msa_max_decode_tokens(), total_q)
        if (
            self.msa_short_table is None
            or self.msa_short_table.numel() < num_kv_heads * max_tokens * topk
        ):
            self.msa_short_table = self.get_empty(
                self.cuda_graph_buffers,
                (num_kv_heads * max_tokens * topk,),
                cache_name="msa_short_table",
                dtype=torch.int32,
                capture_graph=self.is_cuda_graph,
            )
        ar = torch.arange(topk, dtype=torch.int32)
        table = torch.where(ar[None, :] < n_valid.to(torch.int32)[:, None], ar[None, :], -1)
        table = table.unsqueeze(0).expand(num_kv_heads, total_q, topk).contiguous()
        # Uploaded every step, never skipped: the buffer is shared through the CUDA graph buffer pool, so the skip
        # cache's host shadow is not proof of its device contents, and a stale table selects too few blocks.
        step_inputs.copy_(self.msa_short_table[: table.numel()], maybe_pin_memory(table.flatten()))
        self._msa_short_ok = True

    def prepare(self) -> None:
        super(_StockMsaMetadata, self).prepare()
        self._msa_nvfp4_decode_ws = None
        self._check_beam_width()
        # Everything below reads these.
        self._stage_host_lengths()
        # Set first: both _build_msa_fields and _build_step_plans skip the
        # fmha_sm100 preparation the decode kernels replace.
        self._set_decode_span()
        self._build_msa_fields()
        self._check_capture_is_pure_decode()
        self._build_step_plans()

    def _check_beam_width(self) -> None:
        """Fail on beam search, which every MSA site assumes away.

        The decode kernels take one row per request, while a beam batch holds
        beam_width rows, so the block table and lengths handed to them would
        cover only the first 1 / beam_width of the batch.
        """
        if self.beam_width != 1:
            raise NotImplementedError(
                "MiniMax-M3 MSA attention does not support beam search, but this "
                f"step has beam_width={self.beam_width}. Use beam_width=1 or the "
                "non-MSA MiniMax-M3 backend."
            )

    def _set_decode_span(self) -> None:
        """Describe this step's generation rows, ahead of any preparation work.

        The span is a description of the batch, not a choice between kernels:
        the generation rows always run on MiniMax-M3's dedicated decode kernels
        and the context rows always run on fmha_sm100. Whether those kernels
        can serve the run at all is settled once, up front, by
        ensure_msa_available and _validate_decode_kernel_support, so there is
        no per-step verdict here for the FMHA libraries to disagree about.

        The one property of the rows themselves that has to hold is a single
        positive query length across them, which the kernels derive the request
        id from, so a batch without it is rejected rather than served. Under
        speculative decoding that length is the verify window, 1 + draft_len,
        and may not exceed what _validate_decode_kernel_support settled the
        scorer for.
        """
        self._msa_decode_span = None
        self._msa_max_kv_len = 0
        qo_lens_cpu = self.msa_qo_lens_cpu
        kv_lens_cpu = self.msa_kv_lens_cpu
        if qo_lens_cpu is None or kv_lens_cpu is None:
            return
        row_first = int(self.num_contexts or 0)
        row_last = int(qo_lens_cpu.shape[0])
        if row_first >= row_last:
            # Pure prefill: no generation row to describe.
            return
        # Host-side tensors, so these reads do not sync the device.
        gen_qo_lens = qo_lens_cpu[row_first:]
        qo_min, qo_max = int(gen_qo_lens.min()), int(gen_qo_lens.max())
        max_query_len = self._msa_max_decode_query_len()
        if qo_max > max_query_len:
            raise RuntimeError(
                "MiniMax-M3 MSA attention validated its decode kernels for at most "
                f"{max_query_len} query tokens per generation request, but rows "
                f"[{row_first}, {row_last}) carry up to {qo_max}."
            )
        if qo_min != qo_max or qo_max <= 0:
            raise RuntimeError(
                "MiniMax-M3 MSA attention needs one positive query length across a "
                f"step's generation rows, which the decode kernels derive the "
                f"request id from, but rows [{row_first}, {row_last}) carry "
                f"{gen_qo_lens.tolist()}."
            )
        # Staged, i.e. before the overlap scheduler's correction, which only
        # shrinks lengths. That keeps it a valid upper bound even when it is
        # baked into a CUDA graph.
        self._msa_max_kv_len = int(kv_lens_cpu[row_first:].max())
        self._msa_decode_span = MsaDecodeSpan(row_first=row_first, query_len=qo_max)

    def _check_capture_is_pure_decode(self) -> None:
        """Fail if a CUDA graph step carries context rows.

        A context row is planned eagerly, as a plain tuple of per-step tensors
        (see _build_step_plans), so a graph that captured one would replay
        fmha_sm100 against the addresses of a step that has passed. Decode
        needs no such plan, which is why capture is confined to it.
        """
        if self.is_cuda_graph and int(self.num_contexts or 0) > 0:
            raise RuntimeError(
                "MiniMax-M3 MSA attention captured a CUDA graph for a step with "
                f"{int(self.num_contexts)} context requests. Only pure-decode steps "
                "are graph-safe here; see _build_step_plans."
            )

    def _msa_runs_no_fmha(self) -> bool:
        """Whether nothing this step reaches fmha_sm100.

        When True its whole per-step preparation is dead: the plans and the
        flattened msa_kv_indices page table. That is a pure-decode step, since
        the decode kernels then own every row. A mixed step never qualifies, as
        fmha_sm100 still runs the context prefix.
        """
        span = self._msa_decode_span
        return span is not None and span.row_first == 0

    def _msa_proxy_plan_kwargs(
        self,
        fmha_sm100,
        qo_lens_cpu: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
        rows: Optional[Tuple[int, int]],
        page_size: int,
    ) -> dict:
        """Prefill proxy arguments shared with the inline planner through proxy_plan_kwargs."""
        return proxy_plan_kwargs(
            self.prefill_proxy_rule, fmha_sm100, qo_lens_cpu, kv_lens_cpu, rows, page_size
        )

    def _msa_proxy_plan_rows(self) -> Optional[Tuple[int, int]]:
        """Batch rows this step's fmha_sm100 indexer proxy plan must cover.

        The indexer is not split by phase: it runs once per sparse layer over
        the whole batch, so its plan covers whatever the CuTe DSL scorer did
        not take.

        * pure prefill, so no span: the whole batch, the proxy scoring it all;
        * mixed: the context prefix only;
        * pure decode: None, no rows left for the proxy.
        """
        span = self._msa_decode_span
        if span is None:
            return (0, int(self.num_seqs))
        return (0, span.row_first) if span.row_first > 0 else None

    def _msa_attn_plan_rows(self) -> Optional[Tuple[int, int]]:
        """Batch rows the fmha_sm100 attention plans must cover.

        The context prefix, which is the whole of what fmha_sm100 attends: the
        generation rows are the decode kernels' and are never planned for it.
        """
        num_contexts = int(self.num_contexts or 0)
        return (0, num_contexts) if num_contexts > 0 else None

    def _msa_index_kv_dtype(self) -> torch.dtype:
        """dtype of the paged index-K cache, which index Q is cast to.

        The CuTe DSL scorer requires index Q and K to match, and run_indexer
        casts Q to the cache dtype, so the cache decides what the scorer sees.
        """
        indexer_kv_dtype = str(getattr(self.kv_cache_manager, "indexer_kv_dtype", "bf16"))
        # NVFP4 index-K is scored as E4M3: the scorers read its gathered FP8 copy (run_indexer).
        return torch.float8_e4m3fn if indexer_kv_dtype in ("fp8", "nvfp4") else torch.bfloat16

    def _cutedsl_indexer_supported(
        self, *, num_index_heads: int, page_size: int, decode_query_len: int
    ) -> bool:
        """Whether the CuTe DSL scorer accepts this step's geometry."""
        runner = cutedsl_score_runner()
        if runner is None:
            return False
        return bool(
            runner.is_supported(
                q_dtype=self._msa_index_kv_dtype(),
                num_heads=int(num_index_heads),
                # Pinned to MSA_REQUIRED_HEAD_DIM by the backend's constructor.
                head_dim=MSA_REQUIRED_HEAD_DIM,
                page_size=int(page_size),
                max_decode_query_len=int(decode_query_len),
            )
        )

    def _msa_kv_lens_may_change(self) -> bool:
        """Whether kv_lens can change after prepare(): only with speculative decoding.

        max_total_draft_tokens is set by the engine's update_spec_dec_param; the
        other checks mirror TrtllmAttentionMetadata's spec_active.
        """
        params = self.kv_cache_params
        runtime_features = self.runtime_features
        return bool(
            self.max_total_draft_tokens
            or self.draft_kv_cache_manager is not None
            or self.is_spec_decoding_enabled
            or (params is not None and params.num_extra_kv_tokens)
            or (runtime_features is not None and runtime_features.has_speculative_draft_tokens)
        )

    def _fill_tail_in_forward(self) -> None:
        """TAIL_FILL_IN_FORWARD: -1 over msa_out_cache_loc past the live slots prepare() staged (see the prepare()
        comment on padded rows), before anything in the forward reads it."""
        start = self._msa_tail_start
        buf = self.msa_out_cache_loc
        if start is not None and buf is not None and start < buf.shape[0]:
            logger.info_once(
                "[M3 host] MSA out_cache_loc tail filled inside the forward",
                key="msa_tail_fill_in_forward",
            )
            buf[start:].fill_(-1)

    def _kv_update_with_tail(self):
        """The policy's kv_update_tail when this step's update is sure to call it with a tail to fill past the live
        rows (total_q <= start < len(msa_out_cache_loc)); None otherwise, and the tail is filled on its own first."""
        tail_update = getattr(self.msa_policy, "kv_update_tail", None)
        if tail_update is None or not self._msa_fields_ready or not self._msa_kv_lens_dynamic:
            return None
        total_q = int(self.num_tokens)
        start, buf = self._msa_tail_start, self.msa_out_cache_loc
        if int(self.num_seqs) <= 0 or total_q <= 0 or start is None or buf is None:
            return None
        return tail_update if total_q <= start < buf.shape[0] else None

    def on_update_kv_lens(self) -> None:
        """Re-derive lengths, slots and valid-block counts from the corrected kv_lens_cuda.

        The overlap scheduler shortens kv_lens on device after prepare() staged
        full-acceptance values (CUDA-graph warmup restores them the same way
        between forwards). Shrinking keeps the staged page table valid, so only
        the per-row lengths and what derives from them are patched; the clamp
        to msa_kv_lens_staged enforces that. Device-only, capture-safe and
        idempotent; skipped without speculative decoding.

        The correction updates msa_seq_lens_cuda,
        which the CuTe DSL scorer, the Triton sparse decode and the trtllm-gen
        dense decode all read their lengths from; msa_out_cache_loc, the K/V
        and index-K write slots; and the per-token valid-block count the top-k
        selection is bounded by, on whichever buffer this step staged it.
        NVFP4 CSR attention also needs corrected cumulative KV lengths when
        extend_ctx promotes speculative generation rows into the context prefix.
        Staged host bounds remain valid upper bounds as lengths shrink.
        """
        # A new forward: the first dense layer that reads the sub-page table expands it again (msa_subpage_rows), and
        # a pure-decode NVFP4 step's first sparse layer rebuilds the reader's scheduler (msa_nvfp4_decode_workspace).
        self._msa_subpage_expanded = False
        self._msa_nvfp4_decode_ws = None
        tail_update = self._kv_update_with_tail()
        if tail_update is None:
            self._fill_tail_in_forward()
        super(_StockMsaMetadata, self).on_update_kv_lens()
        if not self._msa_fields_ready or not self._msa_kv_lens_dynamic:
            return
        batch = int(self.num_seqs)
        total_q = int(self.num_tokens)
        if batch <= 0 or total_q <= 0:
            return
        if self._msa_kv_update_inputs_pending is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MiniMax-M3 MSA: the deferred KV-update inputs of a context step were first read under CUDA "
                    "graph capture, which would record copies from per-step host buffers"
                )
            self._stage_kv_update_inputs(*self._msa_kv_update_inputs_pending)
        page = int(self.kv_cache_manager.tokens_per_block)
        n_valid_buf = (
            self._msa_prefill_n_valid_blocks
            if self._msa_prefill_n_valid_blocks is not None
            else self.msa_n_valid_blocks
        )
        update_args = (
            self.kv_lens_cuda,
            self.msa_kv_lens_staged,
            self.seq_lens_cuda,
            self.msa_q_batch_row,
            self.msa_q_intra,
            self.msa_block_table,
            page,
            batch,
            total_q,
            self.msa_seq_lens_cuda,
            None if self.msa_cu_kv_lens is None else self.msa_cu_kv_lens[: batch + 1],
            self.msa_out_cache_loc,
            None if n_valid_buf is None else n_valid_buf[:total_q],
        )
        if tail_update is not None:
            if tail_update(*update_args, self._msa_tail_start):
                logger.info_once(
                    "[M3 host] MSA out_cache_loc tail filled by the kv-update launch",
                    key="msa_tail_in_kv_update",
                )
                return
            self._fill_tail_in_forward()
        kv_update = self.msa_policy.kv_update
        if kv_update is not None and kv_update(*update_args):
            return
        # kv_lens_cuda is the attended length (no num_extra_kv_tokens), the same
        # domain as the staged bound and msa_seq_lens_cuda.
        kv_true = torch.minimum(self.kv_lens_cuda[:batch], self.msa_kv_lens_staged[:batch])
        self.msa_seq_lens_cuda[:batch].copy_(kv_true)
        if self.msa_cu_kv_lens is not None:
            self.msa_cu_kv_lens[0].zero_()
            torch.cumsum(kv_true, 0, out=self.msa_cu_kv_lens[1 : batch + 1])

        qbr = self.msa_q_batch_row[:total_q].to(torch.long)
        qo_dev = self.seq_lens_cuda[:batch]
        # Position each query token attends up to.
        pos = kv_true[qbr] - qo_dev[qbr] + self.msa_q_intra[:total_q]

        # KV/idx-K write slots, by the formula build_paged_kv_slot_mapping used
        # for the staged ones: block_table[request, pos // page] * page +
        # pos % page. Positions only move down, so the page is one prepare()
        # staged for that request; a padding row (pos -1) keeps its own first
        # slot, as on the host.
        page = int(self.kv_cache_manager.tokens_per_block)
        table = self.msa_block_table
        pos_slot = pos.clamp_min(0)
        block_col = torch.div(pos_slot, page, rounding_mode="floor").clamp(
            max=int(table.shape[1]) - 1
        )
        slots = table[qbr, block_col.to(torch.long)] * page + torch.remainder(pos_slot, page)
        self.msa_out_cache_loc[:total_q].copy_(slots)

        # Per-token valid-block counts for top-k, as per_token_valid_blocks
        # derives them on the host: ceil((pos + 1) / page), 0 for a row that
        # attends nothing (a CUDA-graph padding row), which the selector and
        # the decode kernel both accept.
        n_valid = torch.div((pos + 1).clamp_min(0) + (page - 1), page, rounding_mode="floor")
        n_valid_buf = (
            self._msa_prefill_n_valid_blocks
            if self._msa_prefill_n_valid_blocks is not None
            else self.msa_n_valid_blocks
        )
        if n_valid_buf is not None:
            n_valid_buf[:total_q].copy_(n_valid.to(torch.int32))

    def _msa_head_counts(self, params) -> Tuple[int, int, int]:
        """(index heads, q heads, KV heads) on this rank for ``params`` under this metadata's mapping, kept per
        (params, mapping) object pair instead of re-derived every step."""
        mapping = self.mapping
        cached = getattr(self, "_msa_head_counts_cache", None)
        if cached is not None and cached[0] is params and cached[1] is mapping:
            return cached[2]
        counts = (params.sharded_index_head_count(mapping), *params.sharded_head_counts(mapping))
        self._msa_head_counts_cache = (params, mapping, counts)
        return counts

    def _build_step_plans(self) -> None:
        """Build the layer-invariant fmha_sm100 plans this step still needs.

        Runs in prepare(), outside CUDA graph capture. The proxy, GQA, and
        dense plans depend only on the per-step sparse geometry (qo/kv lengths,
        head counts, topk, page size), never on the layer, so they are built
        once here and reused by every layer.

        Each plan covers only the rows fmha_sm100 still runs, per
        _msa_proxy_plan_rows and _msa_attn_plan_rows, which leaves a pure
        decode step nothing to plan: its attention is the decode kernels' and
        its block selection the CuTe DSL scorer's. That is what keeps the plans
        off the CUDA-graph path, since a captured step is a pure-decode one
        (_check_capture_is_pure_decode), and so lets them be plain tuples of
        per-step tensors.
        """
        self._msa_prefill_proxy_plan = None
        self._msa_prefill_proxy_kv_indices = None
        self._msa_prefill_proxy_plan_thunk = None
        self._msa_prefill_gqa_plan = None
        self._msa_prefill_dense_plan = None
        self._msa_prefill_dense_plan_thunk = None
        self._msa_prefill_n_valid_blocks = None
        self._msa_prefill_identity = None
        self._msa_short_ok = False
        if not self._msa_fields_ready:
            return
        # Geometry is captured in __post_init__; skip when it is unavailable.
        params = self._msa_params
        if params is None:
            return
        num_index_heads, num_q_heads, num_kv_heads = self._msa_head_counts(params)
        qo_lens_cpu = self.msa_qo_lens_cpu
        kv_lens_cpu = self.msa_kv_lens_cpu
        qo_offset_cpu = self.msa_qo_offset_cpu
        if qo_lens_cpu is None or kv_lens_cpu is None or qo_offset_cpu is None:
            return
        batch = int(qo_lens_cpu.shape[0])
        page_size = int(self.kv_cache_manager.tokens_per_block)
        if self._msa_runs_no_fmha():
            # Pure decode: no plan to build, but the scorer still writes its
            # scores into the proxy scratch and reads the valid-block count.
            self._ensure_msa_decode_scratch_buffers(
                num_index_heads=num_index_heads,
                max_batch=int(self.max_num_sequences),
                capture_graph=self.is_cuda_graph,
                # No proxy plan, so the worst case is the only bound available.
                required_max_k_tiles=self._msa_worst_case_max_k_tiles,
            )
            # One entry per query token: batch * (1 + draft_len) under
            # speculative decoding, batch otherwise.
            n_valid = per_token_valid_blocks(
                qo_lens_cpu, kv_lens_cpu, qo_offset_cpu, causal=True, block_size=page_size
            )
            total_q = int(n_valid.shape[0])
            # Packed but never skipped: on_update_kv_lens rewrites this buffer on the device.
            step_inputs.copy_(self.msa_n_valid_blocks[:total_q], n_valid.to(torch.int32))
            self._stage_msa_short_table(n_valid, params)
            return

        fmha_sm100 = require_msa_module()
        # The main-attention GQA and dense plans need use_fp8_kvcache so the
        # inline sparse-prefill kernel selection matches an FP8 paged cache.
        # The proxy runs over the bf16 index-K cache, so it never needs the
        # flag.
        use_fp8 = self._msa_main_kv_is_fp8()

        def plan_for(
            rows: Optional[Tuple[int, int]], num_kv_splits: int = 1, **plan_kwargs
        ) -> Optional[tuple]:
            """Plan one site over the given rows, or None where it has none.

            Slicing keeps the length tensors' pinned backing, so a single-phase
            plan stages as cheaply as a whole-batch one.
            """
            if rows is None:
                return None
            first, last = rows
            whole = (first, last) == (0, batch)
            return fmha_sm100.fmha_sm100_plan(
                qo_lens_cpu if whole else qo_lens_cpu[first:last],
                kv_lens_cpu if whole else kv_lens_cpu[first:last],
                qo_offset=qo_offset_cpu if whole else qo_offset_cpu[first:last],
                page_size=page_size,
                num_kv_splits=num_kv_splits,
                causal=True,
                **plan_kwargs,
            )

        n_valid_host = per_token_valid_blocks(
            qo_lens_cpu, kv_lens_cpu, qo_offset_cpu, causal=True, block_size=page_size
        )
        total_q = int(n_valid_host.shape[0])
        short_prefill = (
            self.msa_policy.short_sequence_identity
            and self._msa_decode_span is None
            and total_q > 0
            and int(n_valid_host.max()) <= int(params.topk)
        )
        # Proxy plan: MQA (num_kv_heads=1) max-score pass over the index
        # branch; output_maxscore feeds the indexer's top-k block selection.
        # A short pure-prefill step selects every valid block, so it needs none.
        # Its rows are a batch prefix, so their pages prefix msa_kv_indices.
        proxy_rows = None if short_prefill else self._msa_proxy_plan_rows()
        # Bound here, so the deferred build below reads this step's page table, policy and kwargs rule.
        step_kv_indices = self.msa_kv_indices
        proxy_kwargs = self._msa_proxy_plan_kwargs

        def build_proxy_plans() -> tuple:
            """(proxy plan, its page table or None for msa_kv_indices)."""
            segmented = proxy_rows is not None and segmented_proxy_plan(
                fmha_sm100,
                qo_lens_cpu[: proxy_rows[1]],
                qo_offset_cpu[: proxy_rows[1]],
                num_index_heads=num_index_heads,
                page_size=page_size,
                kv_indices=step_kv_indices,
            )
            if segmented:
                plan, plan_kv_indices = segmented
            else:
                plan_kv_indices = None
                plan = plan_for(
                    proxy_rows,
                    num_qo_heads=num_index_heads,
                    num_kv_heads=1,
                    output_maxscore=True,
                    **proxy_kwargs(fmha_sm100, qo_lens_cpu, kv_lens_cpu, proxy_rows, page_size),
                )
            return plan, plan_kv_indices

        if (
            _LAZY_PROXY_PLAN
            and proxy_rows is not None
            and self._msa_decode_span is None
            and prefill_context_scorer_accepts(qo_lens_cpu, kv_lens_cpu, qo_offset_cpu)
        ):
            # MSA_LAZY_PROXY_PLAN: a pure-prefill step whose rows the model's prefill scorer may take (armed, and its
            # lengths are not ones it declines); any layer whose scorer declines reads the plan and builds it, once
            # (see _ensure_proxy_plan).
            self._msa_prefill_proxy_plan_thunk = build_proxy_plans
        else:
            self._msa_prefill_proxy_plan, self._msa_prefill_proxy_kv_indices = build_proxy_plans()
        attn_rows = self._msa_attn_plan_rows()
        # Sparse layers: kv_block_num=topk limits attention to top-k blocks.
        # NVFP4 sparse layers run the MSA CSR kernel, which takes no plan.
        self._msa_prefill_gqa_plan = plan_for(
            None if self.kv_cache_manager.dtype == DataType.NVFP4 else attn_rows,
            num_qo_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            kv_block_num=params.topk,
            use_fp8_kvcache=use_fp8,
        )
        # Dense layers: no kv_block_num, so the full page table is attended. Its only reader is a dense layer
        # (fmha/msa_prefill.py), so MSA_LAZY_DENSE_PLAN defers it to that layer's first read.
        dense_plan = functools.partial(
            plan_for,
            attn_rows,
            num_qo_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            use_fp8_kvcache=use_fp8,
        )
        if _LAZY_DENSE_PLAN and attn_rows is not None:
            self._msa_prefill_dense_plan_thunk = dense_plan
        else:
            self._msa_prefill_dense_plan = dense_plan()
        # Stage the valid-block count to the device once for the whole step
        # (see msa_prefill_n_valid_blocks).
        if total_q > 0:
            dev_buf = self._ensure_prefill_n_valid_buffer(total_q, _cache_device(self))
            dev_buf[:total_q].copy_(n_valid_host.to(torch.int32), non_blocking=True)
            self._msa_prefill_n_valid_blocks = dev_buf[:total_q]
            if short_prefill:
                topk = int(params.topk)
                ar = torch.arange(topk, dtype=torch.int32, device=dev_buf.device)
                table = torch.where(ar[None, :] < dev_buf[:total_q, None], ar[None, :], -1)
                self._msa_prefill_identity = table

    def _build_msa_fields(self) -> None:
        """Populate the MSA cache-write buffers for this step.

        The page table and per-new-token cache slots are derived via the
        build_paged_kv_slot_mapping helper, then copied into the persistent
        buffers. The transient builder tensors are discarded. With speculative
        decoding the inputs for on_update_kv_lens are staged as well.
        """
        self._msa_fields_ready = False
        # Set again below once this step's live slots are staged; until then the forward fills nothing.
        self._msa_tail_start = None
        if not self._msa_buffers_ready:
            return
        request_ids = self.request_ids
        qo_lens_cpu = self.msa_qo_lens_cpu
        kv_lens_cpu = self.msa_kv_lens_cpu
        qo_offset_cpu = self.msa_qo_offset_cpu
        if request_ids is None or qo_lens_cpu is None:
            _fill_unused_slots(self.msa_out_cache_loc, 0)
            return
        batch_size = int(qo_lens_cpu.shape[0])
        if batch_size == 0:
            _fill_unused_slots(self.msa_out_cache_loc, 0)
            return

        kv_cache_manager = self.kv_cache_manager
        cache_device = _cache_device(self)
        page_size = int(kv_cache_manager.tokens_per_block)

        # Built in prepare() (outside capture), so these transients are
        # fine: forwards read only the persistent buffers filled below.
        # qo_offset is the prefix length, so one build covers prefill
        # (num_cached) and decode (kv_len - qo_len).
        mapping = build_paged_kv_slot_mapping(
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            qo_lens_cpu=qo_lens_cpu,
            qo_offset_cpu=qo_offset_cpu,
            device=cache_device,
            # Only out_cache_loc and the host block ids are read here; stage the slots straight from the host
            # (step_inputs.copy_ takes the pinned host slots with or without an h2d pack: the same int32 values, and
            # no [batch, max_seq_len] req_to_token grid built on the device for nothing).
            device_tables=False,
        )
        out_cache_loc = mapping.out_cache_loc
        # Only fmha_sm100 reads the flattened page table (the decode kernels
        # index msa_block_table directly), so a step with no fmha_sm100 work
        # left skips building and staging it.
        needs_flat_page_table = not self._msa_runs_no_fmha()
        kv_indices = (
            # Comes from the same host block ids the mapping was built from,
            # so it costs no device work.
            build_kv_page_indices(mapping.block_ids_cpu, kv_lens_cpu, page_size)
            if needs_flat_page_table
            else None
        )
        total_new_tokens = int(out_cache_loc.shape[0])
        if total_new_tokens > self.msa_out_cache_loc.shape[0]:
            raise ValueError(
                f"MSA out_cache_loc buffer ({self.msa_out_cache_loc.shape[0]}) is "
                f"smaller than the step's new-token count ({total_new_tokens})."
            )
        # The cache writers trim to num_tokens, so that count and the mapping
        # have to describe the same rows. The mapping emits one slot per new
        # token, so they agree unless a caller staged lengths this metadata's
        # seq_lens does not match.
        if total_new_tokens != int(self.num_tokens):
            raise ValueError(
                f"MSA slot mapping covers {total_new_tokens} new tokens, but the "
                f"step's token count is {int(self.num_tokens)}."
            )
        if kv_indices is not None and int(kv_indices.shape[0]) > self.msa_kv_indices.shape[0]:
            raise ValueError(
                f"MSA kv_indices buffer ({self.msa_kv_indices.shape[0]}) is "
                f"smaller than the step's page count ({int(kv_indices.shape[0])})."
            )
        block_ids_cpu = mapping.block_ids_cpu
        block_table_cols = int(block_ids_cpu.shape[1])
        if block_table_cols > self.msa_block_table.shape[1]:
            raise ValueError(
                f"MSA block_table buffer ({self.msa_block_table.shape[1]} columns) is "
                f"smaller than the step's per-request page count ({block_table_cols})."
            )

        step_inputs.copy_(self.msa_out_cache_loc[:total_new_tokens], out_cache_loc)
        # Captured producers also execute padded rows: the fused index producer
        # sits inside the captured region, so trimming it to a host-side count
        # would make its shape dynamic, and a negative slot is what makes those
        # rows cache-write no-ops instead. Invalidate the unwritten tail so they
        # cannot reuse the previous step's live slots, which address real pages.
        if TAIL_FILL_IN_FORWARD:
            self._msa_tail_start = total_new_tokens
        else:
            self._msa_tail_start = None
            _fill_unused_slots(self.msa_out_cache_loc, total_new_tokens)
        if kv_indices is not None:
            step_inputs.copy_(self.msa_kv_indices[: int(kv_indices.shape[0])], kv_indices)

        # 2-D page table and per-request length for the decode kernels,
        # from the same host block ids the flat page table was built from.
        # Columns past a request's page count are left stale rather than
        # cleared: every consumer bounds its walk by seq_lens.
        # With SUBPAGE_IN_GRAPH nothing reads the table on the device before the replay, so it can join the pack;
        # the prepare-time expansion below reads it first.
        block_table_host = maybe_pin_memory(block_ids_cpu.to(torch.int32))
        pack_block_table = self.msa_subpage_block_table is None or SUBPAGE_IN_GRAPH
        if SKIP_UNCHANGED_BLOCK_TABLE:
            block_table_changed = copy_h2d_if_changed(
                self.msa_block_table[:batch_size, :block_table_cols],
                block_table_host,
                pack=pack_block_table,
            )
        else:
            block_table_changed = copy_h2d_pool_shared(
                self.msa_block_table[:batch_size, :block_table_cols],
                block_table_host,
                pack=pack_block_table,
            )
        # Packed only when the device scan below (h2d_cache off) does not read it before the replay.
        if h2d_cache.enabled():
            step_inputs.copy_(self.msa_seq_lens_cuda[:batch_size], kv_lens_cpu)
        else:
            self.msa_seq_lens_cuda[:batch_size].copy_(kv_lens_cpu, non_blocking=True)
        if self.msa_cu_q_lens is not None:
            self._msa_live_batch = batch_size
            qo_lens_cuda = self.msa_qo_lens_cuda[:batch_size]
            if h2d_cache.enabled():
                # Both prefix sums from the host lengths (the values the device scans would give), staged with
                # their leading zero: copies instead of zero / scan kernels between the decode graphs.
                copy_h2d_pool_shared(qo_lens_cuda, qo_lens_cpu, pack=True)
                copy_h2d_pool_shared(
                    self.msa_cu_q_lens[: batch_size + 1],
                    _host_prefix_sum(qo_lens_cpu, self.msa_cu_q_lens.dtype),
                    pack=True,
                )
                # Not through the skip cache: on_update_kv_lens rewrites this buffer on the device.
                step_inputs.copy_(
                    self.msa_cu_kv_lens[: batch_size + 1],
                    _host_prefix_sum(kv_lens_cpu, self.msa_cu_kv_lens.dtype),
                )
            else:
                self.msa_cu_q_lens[0].zero_()
                self.msa_cu_kv_lens[0].zero_()
                qo_lens_cuda.copy_(qo_lens_cpu, non_blocking=True)
                torch.cumsum(
                    qo_lens_cuda,
                    0,
                    out=self.msa_cu_q_lens[1 : batch_size + 1],
                )
                torch.cumsum(
                    self.msa_seq_lens_cuda[:batch_size],
                    0,
                    out=self.msa_cu_kv_lens[1 : batch_size + 1],
                )
            self._set_length_bounds(qo_lens_cpu, kv_lens_cpu, batch_size, page_size)
        # Sub-page expansion for the trtllm-gen dense layers, staged once here
        # instead of once per layer, outside capture into a graph-stable
        # buffer as with the slot table above.
        # With SUBPAGE_IN_GRAPH the forward expands this step's rows instead (msa_subpage_rows).
        self._msa_subpage_expanded = False
        self._msa_subpage_rows = batch_size if SUBPAGE_IN_GRAPH else 0
        if (
            not SUBPAGE_IN_GRAPH
            and self.msa_subpage_block_table is not None
            and block_table_changed
        ):
            write_subpage_block_table(
                self.msa_block_table[:batch_size],
                self._msa_subpages_per_slot,
                self.msa_subpage_block_table[:batch_size],
            )

        self._msa_kv_lens_dynamic = self._msa_kv_lens_may_change()
        if not self._msa_kv_lens_dynamic:
            self._msa_fields_ready = True
            return

        # Only an eager outer forward may defer: on_update_kv_lens runs on the host before that forward's
        # body. A CUDA graph metadata (is_cuda_graph) records on_update_kv_lens into the graph, and a replay
        # runs no host code, so its step stages now.
        if (
            self.msa_policy.lazy_context_kv_update_inputs
            and not self.is_cuda_graph
            and int(self.num_contexts or 0) == batch_size
        ):
            self._msa_kv_update_inputs_pending = (
                qo_lens_cpu,
                kv_lens_cpu,
                total_new_tokens,
                batch_size,
            )
        else:
            self._stage_kv_update_inputs(qo_lens_cpu, kv_lens_cpu, total_new_tokens, batch_size)
        self._msa_fields_ready = True

    def _stage_splitfree_bounds(
        self, qo_lens_cpu: torch.Tensor, kv_lens_cpu: torch.Tensor, batch_size: int
    ) -> None:
        """The split-free cold-chunk forward's host bounds, (largest cached prefix, sum of ceil(q_len / 16)), over the
        whole batch and over its context prefix: its gate and work-item count (msa_prefill._try_splitfree_cold)."""
        qo = qo_lens_cpu[:batch_size].numpy().astype(np.int64)
        prefix = kv_lens_cpu[:batch_size].numpy().astype(np.int64) - qo
        blocks = (qo + 15) // 16
        self._msa_splitfree_bounds = (
            (int(prefix.max()), int(blocks.sum())) if batch_size > 0 else (-1, 0)
        )
        context_rows = min(int(self.num_contexts or 0), batch_size)
        self._msa_context_splitfree_bounds = (
            (int(prefix[:context_rows].max()), int(blocks[:context_rows].sum()))
            if context_rows > 0
            else (-1, 0)
        )

    def _set_length_bounds(
        self, qo_lens_cpu: torch.Tensor, kv_lens_cpu: torch.Tensor, batch_size: int, page_size: int
    ) -> None:
        """The per-step length bounds the CSR kernels and planners size from, over the whole batch and over the context
        prefix (what an NVFP4 sparse layer's CSR kernel covers once the decode kernels take the generation suffix), from
        one numpy view of each host length table (torch's CPU reductions and .item() cost a dispatch each)."""
        qo = qo_lens_cpu.numpy()
        kv = kv_lens_cpu.numpy().astype(np.int64)
        pages = (kv + (page_size - 1)) // page_size
        self._msa_max_q_len = int(qo.max())
        self._msa_max_kv_len_all = int(kv.max())
        self._msa_total_k = int(kv.sum())
        self._msa_total_k_rows = int(pages.sum())
        context_rows = min(int(self.num_contexts or 0), batch_size)
        if context_rows > 0:
            self._msa_context_prefix_bounds = (
                int(qo[:context_rows].max()),
                int(kv[:context_rows].max()),
                int(kv[:context_rows].sum()),
                int(pages[:context_rows].sum()),
            )
        else:
            self._msa_context_prefix_bounds = (0, 0, 0, 0)
        self._stage_splitfree_bounds(qo_lens_cpu, kv_lens_cpu, batch_size)

    def _stage_kv_update_inputs(
        self,
        qo_lens_cpu: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
        total_new_tokens: int,
        batch_size: int,
    ) -> None:
        """Stage on_update_kv_lens' inputs for this step's rows (see msa_q_batch_row)."""
        self._msa_kv_update_inputs_pending = None
        # Inputs for on_update_kv_lens: each query token's (request row, offset
        # in request). Pinned and non-blocking so the copies do not synchronize
        # the stream. The slots themselves come from msa_block_table above.
        # Host arithmetic on a batch-sized vector runs in numpy: torch CPU ops
        # (repeat_interleave above all) cost far more in dispatch and OpenMP
        # fork/join than the arithmetic itself, and this runs every step.
        qo_np = qo_lens_cpu.numpy().astype(np.int64, copy=False)
        batch_row_np = np.repeat(np.arange(batch_size, dtype=np.int32), qo_np)
        starts_np = np.cumsum(qo_np) - qo_np
        intra_np = (
            np.arange(total_new_tokens, dtype=np.int64) - np.repeat(starts_np, qo_np)
        ).astype(np.int32)
        copy_h2d_pool_shared(
            self.msa_q_batch_row[:total_new_tokens],
            maybe_pin_memory(torch.from_numpy(batch_row_np)),
            pack=True,
        )
        copy_h2d_pool_shared(
            self.msa_q_intra[:total_new_tokens],
            maybe_pin_memory(torch.from_numpy(intra_np)),
            pack=True,
        )
        # The staged lens are the upper bound on_update_kv_lens clamps to: the
        # same attended lengths msa_seq_lens_cuda was just filled from, kept
        # apart so the clamp stays fixed however often the hook runs.
        step_inputs.copy_(self.msa_kv_lens_staged[:batch_size], kv_lens_cpu)

    def msa_idx_k_cache(self, layer_idx: int) -> torch.Tensor:
        """Return the paged index-K cache in the HND layout MSA consumes."""
        return self.kv_cache_manager.get_index_k_buffer(layer_idx)

    def msa_write_idx_k(self, layer_idx: int, idx_k: torch.Tensor) -> None:
        """Write the new-token index-K into the side cache at out_cache_loc."""
        cache = self.msa_idx_k_cache(layer_idx)
        sparse_index_dim = int(cache.shape[-1])
        num_tokens = int(idx_k.shape[0])
        write_kv_slots(
            cache,
            self.msa_out_cache_loc[:num_tokens],
            idx_k.reshape(num_tokens, 1, sparse_index_dim),
            # idx_k arrives over the padded token extent; the live prefix is
            # where msa_out_cache_loc stops holding real slots.
            int(self.num_tokens),
            layout="HND",
        )

    def msa_proxy_max_score_view(
        self, num_index_heads: int, plan_max_k_tiles: int, num_tokens: int
    ) -> torch.Tensor:
        """Return a contiguous [num_index_heads, plan_max_k_tiles, num_tokens] view.

        fmha_sm100 ignores the passed tensor's strides and writes a contiguous
        [num_index_heads, plan_max_k_tiles, total_q] block sized by the current
        decode plan, so it must receive a tensor contiguous in exactly that
        shape. The view is taken from the flat store's prefix starting at offset
        0, so its data_ptr is stable for CUDA graph replay. Capture builds the
        decode plan at the worst-case max_k_tiles, so replays only shrink it.
        """
        store = self.msa_max_score
        if plan_max_k_tiles <= 0:
            raise ValueError(
                "The proxy max-score view has no block extent (max_k_tiles="
                f"{plan_max_k_tiles}). Both the fmha_sm100 proxy and the CuTe "
                "DSL scorer address it by block id, so a zero extent would put "
                "their writes past the end of the view."
            )
        numel = num_index_heads * plan_max_k_tiles * num_tokens
        if numel > store.numel():
            raise ValueError(
                f"msa_max_score backing store ({store.numel()} elements) is "
                f"smaller than the proxy view needs ({numel} = {num_index_heads} "
                f"heads * {plan_max_k_tiles} k-tiles * {num_tokens} tokens)."
            )
        return store[:numel].view(num_index_heads, plan_max_k_tiles, num_tokens)


class MiniMaxM31MsaSparseAttention(_StockMsaAttention):
    """MSA-backed MiniMax-M3 sparse attention."""

    Metadata = MiniMaxM31MsaSparseAttentionMetadata
    # This family's MSA context and generation FMHA libraries, ahead of the registry's.
    prepended_fmha_lib_classes = (M31MsaDecodeFmha, M31MsaPrefillFmha)

    @classmethod
    def with_prefill_proxy(cls, rule: PrefillProxyRule) -> type:
        """A subclass whose step metadata plans the prefill indexer proxy pass under ``rule``. A target declares it as
        its ``RuntimeHooks.attention_backend_cls``, so the step metadata the engine builds carries the rule; the
        target's attention layers keep this class, whose forward reads the rule from that metadata."""
        metadata = type(
            cls.Metadata.__name__,
            (cls.Metadata,),
            {"__module__": cls.Metadata.__module__, "prefill_proxy_rule": rule},
        )
        return type(cls.__name__, (cls,), {"__module__": cls.__module__, "Metadata": metadata})

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        quant_config=None,
        *,
        sparse_params,
        **kwargs,
    ):
        TrtllmAttention.__init__(
            self,
            layer_idx,
            num_heads,
            head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=quant_config,
            sparse_params=sparse_params,
            **kwargs,
        )
        self.m3_config = MiniMaxM3SparseConfig.from_sparse_params(
            sparse_params,
            num_q_heads=num_heads,
            num_kv_heads=num_kv_heads or num_heads,
            head_dim=head_dim,
        )
        self.disable_index_value = bool(sparse_params.disable_index_value)
        self.indexer_kv_dtype = str(sparse_params.indexer_kv_dtype)
        self._validate_msa_preconditions()
        self.indexer = MsaIndexer(self.m3_config)

    def _validate_msa_preconditions(self) -> None:
        config = self.m3_config
        if not self.disable_index_value:
            raise NotImplementedError(
                "MSA backend requires disable_index_value=True; the proxy pass "
                "consumes only the max score and has no index-V path."
            )
        if config.head_dim != MSA_REQUIRED_HEAD_DIM:
            raise NotImplementedError(
                f"MSA backend requires head_dim={MSA_REQUIRED_HEAD_DIM}, got {config.head_dim}."
            )
        if config.sparse_index_dim != MSA_REQUIRED_HEAD_DIM:
            raise NotImplementedError(
                f"MSA backend requires sparse_index_dim={MSA_REQUIRED_HEAD_DIM}, "
                f"got {config.sparse_index_dim}."
            )
        if config.topk != MSA_REQUIRED_TOPK:
            raise NotImplementedError(
                f"MSA backend requires topk={MSA_REQUIRED_TOPK}, got {config.topk}."
            )

    def update_quant_config(self, new_quant_config: Optional[QuantConfig]) -> None:
        """Build the FMHA manager, then require the MSA pair among its libraries.

        The base class defers this past __init__ when weight creation is
        deferred, and reruns it whenever the quant config lands, so the pair
        check belongs here rather than with the other preconditions.
        """
        super().update_quant_config(new_quant_config)
        self._validate_fmha_pair()

    def _validate_fmha_pair(self) -> None:
        """Require both halves of the MSA pair on this layer.

        MsaPrefillFmha serves the context phase and MsaDecodeFmha the
        generation phase, and neither will take the other's. Losing one, as a
        TLLM_FMHA_LIBS subset would, leaves that phase to a library that
        refuses it. Checking as they are built reports it once per layer rather
        than on the first step that happens to carry those rows.
        """
        # By class and base class: the family's M31MsaPrefillFmha / M31MsaDecodeFmha are the stock pair's subclasses.
        present = {
            cls.__name__ for fmha in self._fmha_manager.fmha_libs for cls in type(fmha).__mro__
        }
        missing = sorted({"MsaPrefillFmha", "MsaDecodeFmha"} - present)
        if missing:
            raise RuntimeError(
                f"MiniMax-M3 MSA attention layer {self.layer_idx} is missing the FMHA "
                f"{'library' if len(missing) == 1 else 'libraries'} {', '.join(missing)}. "
                "The two are a pair covering one phase each; enable both (msa_prefill "
                "and msa_decode) or none."
            )

    @classmethod
    def support_fused_rope(cls) -> bool:
        # The MiniMax-M3 model layer applies partial RoPE to the main and
        # index branches explicitly.
        return False

    def write_layer_caches(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        idx_k: Optional[torch.Tensor],
        metadata,
        kv_scale_orig_quant: Optional[torch.Tensor] = None,
    ) -> None:
        """Write this layer's new-token K, V and (bf16 indexer) index-K.

        One fused kernel launch when the source/cache layouts allow it, else
        the legacy per-cache writes. The model layer calls this first, so the
        index-K cache is populated before run_indexer's proxy pass reads it,
        and then hands forward() k=v=None: write_msa_phase_kv writes nothing
        for a phase without live K/V, so neither FMHA library repeats the
        write. `idx_k` is None on the FP8 indexer path, where the fused
        producer has already inserted E4M3 index-K into the side cache.
        `metadata` only supplies the step's write slots (msa_out_cache_loc,
        filled by prepare()) and the cache manager.
        """
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_scatter import (
            fused_write_layer_caches,
            fused_write_layer_caches_nvfp4,
        )

        layer_idx = self.layer_idx
        manager = metadata.kv_cache_manager
        if getattr(manager, "is_nvfp4_layer", lambda _: False)(layer_idx):
            if kv_scale_orig_quant is None:
                raise RuntimeError("NVFP4 cache writes require quantization scales")
            buffers = manager.get_buffers(layer_idx, "HND")
            scales = manager.get_block_scale_buffers(layer_idx, "HND")
            idx_cache = metadata.msa_idx_k_cache(layer_idx) if idx_k is not None else None
            if not fused_write_layer_caches_nvfp4(
                buffers[:, 0],
                buffers[:, 1],
                scales[:, 0],
                scales[:, 1],
                idx_cache,
                metadata.msa_out_cache_loc[: k.shape[0]],
                k,
                v,
                idx_k,
                kv_scale_orig_quant,
            ):
                raise RuntimeError(
                    "NVFP4 cache writes require CUDA HND cache views and FP32 scales"
                )
            return
        buffers = metadata.kv_cache_manager.get_buffers(layer_idx, kv_layout="HND")
        k_view, v_view = buffers[:, 0], buffers[:, 1]
        idx_cache = metadata.msa_idx_k_cache(layer_idx) if idx_k is not None else None
        num_tokens = int(k.shape[0])
        out_cache_loc = metadata.msa_out_cache_loc[:num_tokens]
        if fused_write_layer_caches(k_view, v_view, idx_cache, out_cache_loc, k, v, idx_k):
            return
        num_kv_heads = int(k_view.shape[1])
        head_dim = int(k_view.shape[3])
        # The dispatch clips k/v/idx_k to the step's live tokens before this
        # runs, so every supplied row owns a real slot: num_tokens is the live
        # count write_kv_slots requires.
        write_kv_slots(
            k_view,
            out_cache_loc,
            k.reshape(num_tokens, num_kv_heads, head_dim),
            num_tokens,
            layout="HND",
        )
        write_kv_slots(
            v_view,
            out_cache_loc,
            v.reshape(num_tokens, num_kv_heads, head_dim),
            num_tokens,
            layout="HND",
        )
        if idx_k is not None:
            write_kv_slots(
                idx_cache,
                out_cache_loc,
                idx_k.reshape(num_tokens, 1, int(idx_cache.shape[-1])),
                num_tokens,
                layout="HND",
            )

    def run_indexer(
        self,
        idx_q: torch.Tensor,
        idx_k: Optional[torch.Tensor],
        metadata,
        *,
        idx_sm_scale: Optional[float] = None,
        idx_k_prewritten: bool = False,
    ) -> torch.Tensor:
        """Write the index-K cache and return the selected block indices.

        The model layer runs this before forward and threads the result through
        forward_args.sparse_backend_args. Returns [total_q, num_kv_heads, topk].
        The generation rows are scored by the CuTe DSL kernel and any context
        rows by the fmha_sm100 proxy pass, over the plan prepare() built.
        `idx_k_prewritten` marks that the fused per-layer cache write
        (write_layer_caches) already stored this layer's index-K.
        """
        config = self.m3_config
        idx_sm_scale = idx_sm_scale if idx_sm_scale is not None else config.sparse_index_dim**-0.5
        num_tokens = int(idx_q.shape[0])
        # The span says how the scoring is split between the CuTe DSL kernel
        # and the fmha_sm100 proxy pass.
        span = metadata.msa_decode_span
        # Preserve split column views without allowing an implicit copy. The
        # scorer and cache writer below both honor their source strides.
        idx_q_view = idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim)
        idx_k_cache = metadata.msa_idx_k_cache(self.layer_idx)
        configured_for_nvfp4 = self.indexer_kv_dtype == "nvfp4"
        # NVFP4 index-K takes the FP8 indexer's contract (E4M3 index-Q, a cache the fused producer populated) and
        # is scored through its gathered FP8 copy below.
        configured_for_fp8 = self.indexer_kv_dtype == "fp8" or configured_for_nvfp4
        expected_cache_dtype = (
            torch.uint8
            if configured_for_nvfp4
            else torch.float8_e4m3fn
            if configured_for_fp8
            else torch.bfloat16
        )
        if idx_k_cache.dtype != expected_cache_dtype:
            raise ValueError(
                "MiniMax-M3 index-K cache dtype does not match indexer_kv_dtype="
                f"{self.indexer_kv_dtype!r}: expected {expected_cache_dtype}, "
                f"got {idx_k_cache.dtype}."
            )
        if configured_for_fp8:
            if idx_q_view.dtype != torch.float8_e4m3fn or idx_k is not None:
                raise ValueError(
                    "The MiniMax-M3 FP8 indexer requires fused FP8 index-Q and "
                    "an already-populated index-K cache (live index-K must be None)."
                )
        else:
            if idx_q_view.dtype != torch.bfloat16 or idx_k is None or idx_k.dtype != torch.bfloat16:
                live_k_dtype = None if idx_k is None else idx_k.dtype
                raise ValueError(
                    "The MiniMax-M3 BF16 indexer requires BF16 index-Q and a live "
                    f"BF16 index-K tensor; got Q={idx_q_view.dtype}, K={live_k_dtype}."
                )
            # The fused per-layer write (write_layer_caches, signalled by
            # idx_k_prewritten) may already have stored this live bf16 index-K
            # ahead of the proxy pass; write it here only when it did not.
            if not idx_k_prewritten:
                idx_k_view = idx_k.view(num_tokens, 1, config.sparse_index_dim)
                metadata.msa_write_idx_k(self.layer_idx, idx_k_view)
        # The FP8 indexer mirrors vLLM's unscaled E4M3 contract: normalized
        # index Q/K are cast directly and the proxy accumulates their QK scores
        # in FP32. Block ordering is invariant to the omitted positive scale.
        # The fused production path arrives here with E4M3 Q and an already
        # populated cache; the BF16 path writes its live K above unless the
        # fused per-layer write already did.

        # Inputs for the CuTe DSL scorer, which takes this step's generation
        # span. Left None on a pure-prefill step, which has no span, so the
        # proxy plan scores the whole batch instead. gen_first is the span's
        # first query token: the scorer takes [gen_first, num_tokens) over rows
        # [ctx_rows, row_last), the proxy the context prefix ahead of both.
        identity = metadata._msa_prefill_identity
        if span is None and identity is not None and int(identity.shape[0]) == num_tokens:
            # Short pure-prefill step: every token selects all its valid blocks (staged once per step).
            num_kv_heads = int(self.indexer.config.num_kv_heads)
            return identity.unsqueeze(1).expand(num_tokens, num_kv_heads, int(identity.shape[1]))
        # NVFP4 replaces both page tables with ones addressing its gathered copy; the stock path reads them as staged
        # (after the prefill scorer hook below: under MSA_LAZY_PROXY_PLAN that read builds the step's proxy plan).
        step_block_table = None
        kv_indices = None
        # DECODE_NVFP4_READER: a pure-decode step has no context rows to gather; the Q8KV4 decode reader scores its
        # generation rows straight from the NVFP4 pages below, under CUDA graph capture too.
        decode_reader = configured_for_nvfp4 and span is not None and span.row_first == 0
        if configured_for_nvfp4:
            from .kernels import nvfp4_index_k

            nvfp4_pages = idx_k_cache
        if configured_for_nvfp4 and not decode_reader:
            # NVFP4 index-K: gather the step's NVFP4 pages into contiguous E4M3 pages (the keys vLLM's NVFP4
            # prefill indexer scores) and point both page tables at that copy; the scorers below run unchanged.
            # Eager only: the gather sizes itself from the host lengths.
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MiniMax-M3 NVFP4 index-K: a step with context rows gathers pages eagerly and cannot run under "
                    "CUDA graph capture"
                )
            rows = int(metadata.num_seqs)
            # MIX_NVFP4_READER: a mixed step gathers only its context rows' pages (they are the prefix of the
            # flattened page order the proxy plan addresses); the generation rows read the NVFP4 pages below.
            mix_reader = _MIX_NVFP4_READER and span is not None and span.row_first > 0
            if mix_reader:
                rows = int(span.row_first)
            # NVFP4_STEP_CACHE: the compact page list, its tables and the gather buffer depend on the step only
            # (block table, lengths, rows), not the layer: build them for the first sparse layer of the step and
            # reuse them; each layer still gathers its own cache into the buffer. Keyed by the host lengths object
            # itself (prepare() stages a new one every step, and the cache holds it, so its identity is not reused)
            # plus rows and the block table buffer, whose only writer is prepare(); inference tensors carry no
            # version counter. Kill switch: TRTLLM_M31_DISABLE_NVFP4_STEP_CACHE=1 (per-layer build, as before).
            bt, kvl = metadata.msa_block_table, metadata.msa_kv_lens_cpu
            key = (rows, bt.data_ptr())
            cached = None if _NVFP4_STEP_CACHE_OFF else getattr(metadata, "_nvfp4_step_pages", None)
            if cached is None or cached[0] is not kvl or cached[1] != key:
                page_ids, kv_indices, step_block_table = nvfp4_index_k.compact_step_pages(
                    bt, kvl, rows
                )
                gather_out = torch.empty(
                    (int(page_ids.shape[0]), 1, 128, 128),
                    dtype=torch.float8_e4m3fn,
                    device=bt.device,
                )
                cached = (kvl, key, page_ids, kv_indices, step_block_table, gather_out)
                if not _NVFP4_STEP_CACHE_OFF:
                    metadata._nvfp4_step_pages = cached
            _, _, page_ids, kv_indices, step_block_table, gather_out = cached
            idx_k_cache = nvfp4_index_k.gather_fp8(idx_k_cache, page_ids, gather_out)
        else:
            mix_reader = False
        if (
            span is None
            and configured_for_fp8
            and getattr(self.indexer, "prefill_scorer_hook", None) is not None
        ):
            # A model's prefill context scorer (MsaIndexer.prefill_scorer_hook) on a pure-prefill step, ahead of any
            # read of the step's proxy plan: a step it takes reads none, so MSA_LAZY_PROXY_PLAN builds none. Its page
            # table is the step's flattened one (NVFP4: the gathered copy's; else msa_kv_indices, never the
            # segmented proxy plan's copy).
            n_valid_blocks = metadata.msa_prefill_n_valid_blocks
            table = self.indexer.select_prefill_hooked(
                idx_q_view,
                idx_k_cache,
                metadata.msa_qo_lens_cpu,
                metadata.msa_kv_lens_cpu,
                metadata.msa_qo_offset_cpu,
                kv_indices if kv_indices is not None else metadata.msa_kv_indices,
                None if n_valid_blocks is None else n_valid_blocks[:num_tokens],
            )
            if table is not None:
                return table
        if kv_indices is None:
            kv_indices = metadata.msa_prefill_proxy_kv_indices
        block_table = None
        seq_lens_cuda = None
        decode_query_len = None
        gen_first = 0
        ctx_rows = 0
        gen_scores = None
        if span is not None:
            ctx_rows = span.row_first
            decode_query_len = span.query_len
            row_last = int(metadata.num_seqs)
            # Derived from the row count and the uniform query length, as
            # PhasedFmha derives the attention phase's token offset, so the
            # scorer and the decode kernels agree on the boundary.
            gen_first = num_tokens - decode_query_len * (row_last - ctx_rows)
            block_table = (
                step_block_table
                if step_block_table is not None and not mix_reader
                else metadata.msa_block_table
            )[ctx_rows:row_last]
            seq_lens_cuda = metadata.msa_seq_lens_cuda[ctx_rows:row_last]
        # One selection path, over the scratch prepare() staged for whichever
        # scorer owns the rows: a span starting at row 0 leaves the CuTe DSL
        # kernel every row and the graph-stable valid-block buffer, anything
        # else keeps a proxy plan and the per-step count. When neither is
        # present (a standalone test that skips prepare) select_blocks plans
        # inline and computes the valid-block count itself.
        proxy_plan = metadata.msa_prefill_proxy_plan
        if proxy_plan is None and span is not None and span.row_first == 0:
            # No proxy plan to read max_k_tiles from for the contiguous score
            # view, so it is shaped to the worst case, which the scorer
            # accepts: it takes every score stride at runtime.
            max_score = metadata.msa_proxy_max_score_view(
                config.num_index_heads, metadata.msa_worst_case_max_k_tiles, num_tokens
            )
            n_valid_blocks = metadata.msa_n_valid_blocks[:num_tokens]
        else:
            n_valid_blocks = metadata.msa_prefill_n_valid_blocks
            if n_valid_blocks is not None:
                n_valid_blocks = n_valid_blocks[:num_tokens]
            # The scorer fills the buffer it is handed, shaped to the span's
            # tokens alone: the proxy writes its own half as a contiguous
            # [heads, k_tiles, tokens] block (see msa_proxy_max_score_view) and
            # so cannot take a slice of this one. The span's tokens are at most
            # a decode step's worth, which is what the store was sized for.
            max_score = (
                metadata.msa_proxy_max_score_view(
                    config.num_index_heads,
                    metadata.msa_worst_case_max_k_tiles,
                    num_tokens - gen_first,
                )
                if span is not None
                else None
            )
        if mix_reader or decode_reader:
            # The generation span's scores in the selector's layout, at the store's tile width.
            tiles = int(max_score.shape[1])
            if mix_reader:
                # The step workspace is built once per step (keyed like the page cache).
                ws_key = (metadata.msa_kv_lens_cpu, ctx_rows, tiles)
                ws = getattr(metadata, "_mix_nvfp4_ws", None)
                if ws is None or ws[0] is not ws_key[0] or ws[1:3] != ws_key[1:]:
                    ws = (*ws_key, nvfp4_index_k.decode_history_workspace(seq_lens_cuda, tiles))
                    metadata._mix_nvfp4_ws = ws
                workspace = ws[3]
            else:
                workspace = metadata.msa_nvfp4_decode_workspace(row_last, tiles)
            gen_scores = nvfp4_index_k.score_decode_rows(
                idx_q_view[gen_first:],
                nvfp4_pages,
                block_table[:, :tiles],
                seq_lens_cuda,
                decode_query_len,
                int(config.num_index_heads),
                workspace,
            )
            if mix_reader:
                _log_mix_reader_taken(ctx_rows, num_tokens - gen_first, decode_query_len)
            else:
                _log_decode_reader_taken(row_last, decode_query_len)
        self.indexer.max_row_blocks = metadata.msa_max_blocks_per_seq or None
        return self.indexer.select_blocks(
            idx_q_view,
            idx_k_cache,
            idx_sm_scale=idx_sm_scale,
            kv_indices=kv_indices,
            qo_lens_cpu=metadata.msa_qo_lens_cpu,
            kv_lens_cpu=metadata.msa_kv_lens_cpu,
            qo_offset_cpu=metadata.msa_qo_offset_cpu,
            proxy_plan=proxy_plan,
            proxy_rule=metadata.prefill_proxy_rule,
            max_score=max_score,
            n_valid_blocks=n_valid_blocks,
            require_cutedsl=span is not None,
            block_table=block_table,
            seq_lens_cuda=seq_lens_cuda,
            decode_query_len=decode_query_len,
            gen_token_first=gen_first,
            ctx_rows=ctx_rows,
            gen_scores=gen_scores,
        )

    def sparse_attn_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata,
        forward_args: "AttentionForwardArgs",
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        # The model layer runs run_indexer and passes the selected blocks
        # through the sparse backend payload.
        sparse_backend_args = forward_args.sparse_backend_args
        topk_indices = sparse_backend_args.topk_indices if sparse_backend_args is not None else None
        return topk_indices, None

    def sparse_kv_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata,
        forward_args: "AttentionForwardArgs",
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return None, None


__all__ = [
    "MiniMaxM31MsaSparseAttention",
    "MiniMaxM31MsaSparseAttentionMetadata",
]
