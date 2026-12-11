# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash FP8 unified ModelingV2 target for SM_103 (``hy4_flash_fp8__sm_103__unified``).

Full 42-layer text backbone serving ``tep2``, ``tp4``, ``tep4``, ``dep4``, and ``tep8``
with BF16 or FP8 MLA KV cache, CUDA graphs ``[1..64]``, overlap scheduler, chunked prefill,
KV block (prefix) reuse, and disaggregated serving:

- 4-stream identity Hyper-Connections (iHC) via fused ``ihc_pre_post`` / ``ihc_pre`` /
  ``ihc_post`` / ``ihc_head``.
- Hybrid Gated MLA: 12 sparse IndexPool layers (32 heads, top-2048, RoPE theta 1e7) +
  30 SWA layers (64 heads, window 512, RoPE theta 1e4), unified on ``flashinfer_sparse_mla``
  with native FP32 learnable sinks and ``sigmoid_gate_mul`` output gating.
- Layer 0 BF16 dense FFN (13824) and Layers 1..41 FP8 128x128 LatentMoE (512 experts,
  top-16, latent/expert intermediate 1536, SwiGLU clamp 10.0, scaling 3.998) + BF16 shared
  expert.
- Engram memory on 0-based layers ``[1, 11, 21, 31]`` (1-based ``[2, 12, 22, 32]``) backed
  by node-shared CUDA VMM host-NUMA pinned FP8+scale tables (66.1 GB/node, 0 GB GPU HBM)
  and CUDA-graph-safe per-request ``EngramHistorySlots`` seeded via engine step hooks.
- FP32-output vocab-parallel (or dep4 replicated) LM head via ``cublas_mm(..., out_dtype=fp32)``.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._ipc_utils import can_access_peer
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import (
    AUTO as AR_AUTO,
    NONE as AR_NONE,
    allreduce,
    allreduce_group_args,
)
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping as ParallelMapping

from ..input_processor import HYV4FlashInputProcessor
from ..routing import hy4_flash_model_refused
from . import vision as _vision
from . import weights as _weights
from .dfly import Hy4FlashDFlyDrafter
from .vision import Hy4FlashVisionTower
from .ops.activation.sigmoid_gate_mul import sigmoid_gate_mul
from .ops.attention.flashinfer_sparse_mla import (
    DEFAULT_SOFTMAX_SCALE,
    WORKSPACE_BYTES,
    counter_bytes,
    flashinfer_sparse_mla,
)
from .ops.attention.indexpool_select import indexpool_select
from .ops.attention.indexpool_update import INDEX_ROPE_THETA, indexpool_update
from .ops.attention.mla_mrope_kv_append import (
    SPARSE_ROPE_THETA,
    SWA_ROPE_THETA,
    build_mrope_cos_sin_cache,
    mla_mrope_kv_append,
)
from .ops.attention.swa_window_indices import swa_window_indices
from .ops.engram.engram_gated_combine import DEFAULT_EPS as ENGRAM_COMBINE_EPS
from .ops.engram.engram_gated_combine import engram_gated_combine
from .ops.engram.engram_hash_lookback import (
    DEFAULT_RING_SIZE,
    LOOKUP_TABLE_SIZE,
    engram_hash_lookback,
)
from .ops.engram.engram_uva_gather_norm import DEFAULT_EPS as ENGRAM_NORM_EPS
from .ops.engram.engram_uva_gather_norm import engram_uva_gather_norm
from .ops.gemm.fp8_blockwise_gemm import fp8_blockwise_gemm
from .ops.moe.fp8_block_scale_moe_runner import (
    ROUTING_DEEPSEEK_V3,
    fp8_block_scale_moe_runner,
)
from .ops.quantization.fp8_quantize_1x128 import fp8_quantize_1x128
from .ops.residual.ihc_pre_post import ihc_head, ihc_post, ihc_pre, ihc_pre_post
from .pool import TOKENS_PER_BLOCK, Hy4FlashKVCacheManager
from .weights import Hy4FlashDims, LayerWeights

#: Maximum RoPE positions precomputed in cos_sin_cache (covers 5120 text + multimodal grids).
_DEFAULT_ROPE_CACHE_LEN = 131_072
#: Initial static capacity for CUDA-graph request-slot and arange buffers.
_INITIAL_MAX_SLOTS = 256
_INITIAL_MAX_ROWS = 8192


class _Comm:
    """TP/ADP collectives for ``hy4_flash_fp8__sm_103__unified``."""

    def __init__(self, mapping: ParallelMapping) -> None:
        self.world_size = int(mapping.world_size)
        self.tp_size = int(mapping.tp_size)
        self.attn_dp = bool(mapping.enable_attention_dp)
        self.attn_tp = 1 if self.attn_dp else self.tp_size
        self.group = list(mapping.tp_group)
        self.process_group = (
            mapping.tp_group_pg.boxed()
            if (self.world_size > 1 and mpi_disabled())
            else None
        )
        self._ar_args: Optional[dict] = None
        if self.attn_tp > 1:
            use_ipc = (
                mapping.tp_size <= getattr(mapping, "gpus_per_node", mapping.tp_size)
                and can_access_peer(mapping)
            )
            strategy = AR_AUTO if use_ipc else int(AllReduceStrategy.NCCL)
            self._ar_args = allreduce_group_args(mapping, strategy)

    def allreduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.attn_tp <= 1 or self._ar_args is None:
            return x
        return allreduce(
            x.contiguous(),
            None,
            None,
            None,
            None,
            op=AR_NONE,
            eps=0.0,
            trigger_completion_at_end=False,
            **self._ar_args,
        )

    def allgather(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size <= 1:
            return x
        return allgather(x.contiguous(), None, self.group, self.process_group)

    def reducescatter(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size <= 1:
            return x
        return reducescatter(x.contiguous(), None, self.group, self.process_group)


class EngramHistorySlots:
    """CUDA-graph-safe per-request 2-token Engram history ring + engine step-hook seeding."""

    def __init__(self, device: torch.device, max_slots: int = _INITIAL_MAX_SLOTS) -> None:
        self.device = device
        self.ring = DEFAULT_RING_SIZE
        self._capacity = max(64, int(max_slots))
        self.dummy = self._capacity
        # Row ``dummy`` absorbs writes from padded CUDA-graph rows and non-final chunk rows.
        self.hist = torch.zeros(
            (self._capacity + 1, self.ring), dtype=torch.int32, device=device
        )
        self.req_slot = torch.full(
            (max(self._capacity, 512),), self.dummy, dtype=torch.int32, device=device
        )
        self.commit_end_pos = torch.zeros_like(self.req_slot)
        self._rid_to_slot: dict[int, int] = {}
        self._free: list[int] = list(range(self._capacity - 1, -1, -1))
        self._prev_ids: Optional[list[tuple[int, bool]]] = None
        self._prev_reqs: int = 0

    def reserve(self, needed: int) -> None:
        target = max(needed + 16, self._capacity)
        if target <= self._capacity:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"EngramHistorySlots cannot grow from {self._capacity} to {target} "
                "during CUDA graph capture"
            )
        old_cap = self._capacity
        old_dummy = self.dummy
        new_hist = torch.zeros((target + 1, self.ring), dtype=torch.int32, device=self.device)
        new_hist[:old_cap].copy_(self.hist[:old_cap])
        self.hist = new_hist
        self._capacity = target
        self.dummy = target
        self.req_slot = torch.full(
            (max(target, self.req_slot.shape[0]),), self.dummy, dtype=torch.int32, device=self.device
        )
        self.commit_end_pos = torch.zeros_like(self.req_slot)
        self._free.extend(range(target - 1, old_cap - 1, -1))
        self._prev_ids = None
        del old_dummy

    def acquire(self, request_id: int, live_ids: set[int]) -> tuple[int, bool]:
        slot = self._rid_to_slot.get(request_id)
        if slot is not None:
            return slot, False
        if not self._free:
            # Reclaim any orphaned slots not in current live batch before growing.
            stale = [rid for rid in self._rid_to_slot if rid not in live_ids]
            for rid in stale:
                self._free.append(self._rid_to_slot.pop(rid))
        if not self._free:
            self.reserve(self._capacity * 2)
        slot = self._free.pop()
        self._rid_to_slot[request_id] = slot
        return slot, True

    def release(self, request_id: int) -> None:
        slot = self._rid_to_slot.pop(request_id, None)
        if slot is not None:
            self._free.append(slot)
        self._prev_ids = None

    def on_step(
        self,
        scheduled_requests,
        kvm,
        lookup_table: torch.Tensor,
        pad_id: int,
    ) -> None:
        """Assign slots for this step's requests and seed lookback history for new requests."""
        reqs = list(scheduled_requests.context_requests) + list(
            scheduled_requests.generation_requests
        )
        if kvm is not None:
            max_bs = int(getattr(kvm, "max_batch_size", 0) or 0)
            if max_bs > 0:
                self.reserve(max_bs)
        ids = [
            (r.py_request_id, bool(getattr(r, "is_dummy", False)))
            for r in reqs
        ]
        if ids == self._prev_ids:
            return
        self._prev_ids = ids
        live = {rid for rid, is_dummy in ids if not is_dummy}
        look = self.ring

        slots: list[int] = []
        seed_flat: list[int] = []
        seed_raw_tok: list[int] = []
        for req in reqs:
            if getattr(req, "is_dummy", False):
                slots.append(self.dummy)
                continue
            rid = req.py_request_id
            slot, is_new = self.acquire(rid, live)
            if is_new:
                if getattr(req, "is_context_init_state", False):
                    p0 = int(getattr(req, "context_current_position", 0))
                else:
                    p0 = max(0, int(req.get_num_tokens(0)) - 1)
                lo = max(0, p0 - look)
                toks = req.get_tokens_range(0, lo, p0) if p0 > lo else []
                for idx_k, pos in enumerate(range(lo, p0)):
                    seed_flat.append(slot * self.ring + (pos % self.ring))
                    seed_raw_tok.append(int(toks[idx_k]))
            slots.append(slot)

        n_write = max(len(slots), self._prev_reqs)
        if n_write > self.req_slot.shape[0]:
            self.req_slot = torch.full(
                (max(n_write, self._capacity),), self.dummy, dtype=torch.int32, device=self.device
            )
            self.commit_end_pos = torch.zeros_like(self.req_slot)
        if n_write > 0:
            host_slots = np.full(n_write, self.dummy, dtype=np.int32)
            if slots:
                host_slots[: len(slots)] = slots
            self.req_slot[:n_write].copy_(
                torch.from_numpy(host_slots).to(self.device, non_blocking=True)
            )

        if seed_flat:
            flat_idx = torch.tensor(seed_flat, dtype=torch.int64, device=self.device)
            raw_ids = torch.tensor(seed_raw_tok, dtype=torch.int64, device=self.device)
            table_len = lookup_table.shape[0]
            in_range = (raw_ids >= 0) & (raw_ids < table_len)
            safe_ids = torch.where(in_range, raw_ids, pad_id)
            comp = lookup_table[safe_ids].to(torch.int32)
            self.hist.view(-1).index_copy_(0, flat_idx, comp)

        self._prev_reqs = len(slots)


class MRoPEBatchState:
    """CUDA-graph-safe per-request 3D MRoPE context coordinates and decode position deltas.

    Populated outside CUDA graph capture in ``prepare_request_inputs``:
    - Context requests carry ``mrope_config["mrope_position_ids"]`` (``[3, 1, L]``) in
      ``ctx_mrope_ids`` for eager 3D MRoPE prefill / chunked prefill.
    - Every request's scalar ``mrope_position_deltas`` (0 for text-only and dummy rows) is cached
      by ``py_request_id`` and written asynchronously into the static CUDA buffer ``req_delta`` so
      both standard decode (``gen_width=1``) and DFly2 spec-verify (``gen_width=draft_len+1``)
      replay inside captured CUDA graphs with exact shifted RoPE positions.
    """

    def __init__(self, device: torch.device, max_slots: int = _INITIAL_MAX_SLOTS) -> None:
        self.device = device
        self._capacity = max(512, int(max_slots))
        self.req_delta = torch.zeros((self._capacity,), dtype=torch.int32, device=device)
        self._rid_to_delta: dict[int, int] = {}
        self._prev_deltas: Optional[list[int]] = None
        self._prev_reqs: int = 0
        self._device_has_nonzero: bool = False
        self.ctx_mrope_ids: Optional[list[Optional[torch.Tensor]]] = None

    def reserve(self, needed: int) -> None:
        target = max(needed + 16, self._capacity)
        if target <= self._capacity:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MRoPEBatchState cannot grow from {self._capacity} to {target} "
                "during CUDA graph capture"
            )
        old_cap = self._capacity
        new_delta = torch.zeros((target,), dtype=torch.int32, device=self.device)
        new_delta[:old_cap].copy_(self.req_delta[:old_cap])
        self.req_delta = new_delta
        self._capacity = target
        self._prev_deltas = None

    def release(self, request_id: int) -> None:
        self._rid_to_delta.pop(request_id, None)
        self._prev_deltas = None

    def consume_ctx_mrope(self) -> Optional[list[Optional[torch.Tensor]]]:
        ctx = self.ctx_mrope_ids
        self.ctx_mrope_ids = None
        return ctx

    def on_step(self, scheduled_requests, kvm) -> None:
        if kvm is not None:
            max_bs = int(getattr(kvm, "max_batch_size", 0) or 0)
            if max_bs > 0:
                self.reserve(max_bs)

        ctx_reqs = list(scheduled_requests.context_requests)
        gen_reqs = list(scheduled_requests.generation_requests)

        # Always refresh context MRoPE list (handles multi-chunk prefill on the same request_id).
        if ctx_reqs:
            ctx_ids: list[Optional[torch.Tensor]] = []
            has_any = False
            for req in ctx_reqs:
                mm_data = getattr(req, "py_multimodal_data", None)
                mrope_cfg = mm_data.get("mrope_config") if isinstance(mm_data, dict) else None
                pos_ids = (
                    mrope_cfg.get("mrope_position_ids") if isinstance(mrope_cfg, dict) else None
                )
                if pos_ids is not None:
                    has_any = True
                ctx_ids.append(pos_ids)
            self.ctx_mrope_ids = ctx_ids if has_any else None
        else:
            self.ctx_mrope_ids = None

        reqs = ctx_reqs + gen_reqs
        deltas: list[int] = []
        for req in reqs:
            if getattr(req, "is_dummy", False):
                deltas.append(0)
                continue
            rid = req.py_request_id
            delta = self._rid_to_delta.get(rid)
            if delta is None:
                mm_data = getattr(req, "py_multimodal_data", None)
                mrope_cfg = mm_data.get("mrope_config") if isinstance(mm_data, dict) else None
                raw_delta = (
                    mrope_cfg.get("mrope_position_deltas")
                    if isinstance(mrope_cfg, dict)
                    else None
                )
                if raw_delta is not None:
                    if isinstance(raw_delta, torch.Tensor):
                        delta = int(raw_delta.reshape(-1)[0].item())
                    else:
                        delta = int(raw_delta)
                    self._rid_to_delta[rid] = delta
                else:
                    delta = 0
            deltas.append(delta)

        if deltas != self._prev_deltas:
            n_write = max(len(deltas), self._prev_reqs)
            if n_write > self.req_delta.shape[0]:
                self.reserve(n_write)
            if n_write > 0:
                if any(d != 0 for d in deltas):
                    host_deltas = np.zeros(n_write, dtype=np.int32)
                    host_deltas[: len(deltas)] = deltas
                    self.req_delta[:n_write].copy_(
                        torch.from_numpy(host_deltas).to(self.device, non_blocking=True)
                    )
                    self._device_has_nonzero = True
                elif self._device_has_nonzero:
                    self.req_delta[:n_write].zero_()
                    self._device_has_nonzero = False
            self._prev_deltas = list(deltas)
            self._prev_reqs = len(deltas)


class _MlaWorkspace:
    """Shared TRTLLM-GEN workspace (>=32 MiB) and multi-CTA counter buffer."""

    def __init__(self, device: torch.device, max_local_heads: int) -> None:
        self.device = device
        self.max_local_heads = max(4, int(max_local_heads))
        self.sm_count = (
            int(torch.cuda.get_device_properties(device).multi_processor_count)
            if device.type == "cuda"
            else 1
        )
        self.workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self._counter_rows = _INITIAL_MAX_ROWS
        c_bytes = counter_bytes(self._counter_rows, self.max_local_heads, self.sm_count)
        self.counter = torch.zeros(max(16, c_bytes), dtype=torch.uint8, device=device)

    def ensure_rows(self, rows: int, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        if rows > self._counter_rows or heads > self.max_local_heads:
            self._counter_rows = max(rows, self._counter_rows)
            self.max_local_heads = max(heads, self.max_local_heads)
            c_bytes = counter_bytes(self._counter_rows, self.max_local_heads, self.sm_count)
            self.counter = torch.zeros(max(16, c_bytes), dtype=torch.uint8, device=self.device)
        return self.workspace, self.counter


@dataclass
class _StepInputs:
    """Per-step device schedule tensors passed through all 42 layers."""

    num_tokens: int
    req_indices: torch.Tensor  # [T] int32
    kv_positions: torch.Tensor  # [T] int32
    rope_positions: torch.Tensor  # [T] or [3, T] int32/int64
    sparse_bt: Optional[torch.Tensor]  # [num_seqs_cap, max_blocks] int32
    swa_bt: Optional[torch.Tensor]  # [num_seqs_cap, max_blocks] int32
    swa_indices: Optional[torch.Tensor]  # [T, 512] int32
    swa_lengths: Optional[torch.Tensor]  # [T] int32 (>= 1)
    engram_hash_ids: Optional[torch.Tensor]  # [T, num_engram, 16] int64
    engram_mask: Optional[torch.Tensor]  # [T] bool
    dp_pad_rows: int  # extra rows to pad for uniform dep4 allgather/reducescatter
    # DFly2 speculative-decoding state (None / False when feature is off)
    gen_width: int = 1
    ctx_end_positions: Optional[torch.Tensor] = None
    engram_deferred_commit: bool = False
    capture_topk_map: Optional[Mapping[int, int]] = None
    capture_gather_ids: Optional[torch.Tensor] = None
    captured_topk_indices: Optional[list[Optional[torch.Tensor]]] = None
    captured_topk_lengths: Optional[list[Optional[torch.Tensor]]] = None


class Hy4FlashPrefillTarget:
    """Stateless step target for context, chunked prefill, and mixed prefill+decode steps."""

    def forward(
        self,
        core: "Hy4FlashFp8Sm103UnifiedCore",
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        inputs_embeds: Optional[torch.Tensor],
        *,
        gen_width: int = 1,
        defer_engram_commit: bool = False,
        capture_topk_map: Optional[Mapping[int, int]] = None,
        capture_gather_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, _StepInputs]:
        step = core._build_step(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds=inputs_embeds,
            is_decode=False,
            gen_width=gen_width,
            defer_engram_commit=defer_engram_commit,
            capture_topk_map=capture_topk_map,
            capture_gather_ids=capture_gather_ids,
        )
        return core._run_layers(attn_metadata, input_ids, inputs_embeds, step), step


class Hy4FlashDecodeTarget:
    """Stateless CUDA-graph-capturable step target for generation-only decode/verify steps."""

    def forward(
        self,
        core: "Hy4FlashFp8Sm103UnifiedCore",
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        inputs_embeds: Optional[torch.Tensor],
        *,
        gen_width: int = 1,
        defer_engram_commit: bool = False,
        capture_topk_map: Optional[Mapping[int, int]] = None,
        capture_gather_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, _StepInputs]:
        step = core._build_step(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds=inputs_embeds,
            is_decode=True,
            gen_width=gen_width,
            defer_engram_commit=defer_engram_commit,
            capture_topk_map=capture_topk_map,
            capture_gather_ids=capture_gather_ids,
        )
        return core._run_layers(attn_metadata, input_ids, inputs_embeds, step), step


class _Fp32OutLMHead(nn.Module):
    """FP32-output LM head using certified ``cublas_mm(..., out_dtype=fp32)`` + ``allgather``."""

    def __init__(
        self,
        dims: Hy4FlashDims,
        comm: _Comm,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.vocab_size = dims.vocab_size
        self.num_embeddings = dims.vocab_size
        self.embedding_dim = dims.hidden_size
        self.vocab_local = dims.vocab_local
        self.attn_tp = dims.attn_tp
        self.gather_output = True
        self.context_logits_workspace = None
        self.comm = comm
        self.dtype = torch.bfloat16
        self.weight = nn.Parameter(
            torch.empty((dims.vocab_local, dims.hidden_size), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        del args, kwargs
        x = hidden_states.contiguous()
        m = x.shape[0]
        if m == 0:
            return torch.empty((0, self.vocab_size), dtype=torch.float32, device=x.device)
        logits_local = cublas_mm(x, self.weight.t(), out_dtype=torch.float32)
        if self.attn_tp <= 1:
            return logits_local
        gathered = self.comm.allgather(logits_local)
        return (
            gathered.view(self.attn_tp, m, self.vocab_local)
            .transpose(0, 1)
            .reshape(m, self.vocab_size)
        )


class Hy4FlashFp8Sm103UnifiedCore(DecoderModel):
    """Core 42-layer Hy4-Flash decoder owning backbone weights, workspaces, and Engram state."""

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        self.pretrained_config = model_config.pretrained_config
        self.dims = Hy4FlashDims.from_config(model_config.pretrained_config, model_config.mapping)
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        self._device = device
        self.comm = _Comm(model_config.mapping)

        d = self.dims
        self.embed_tokens = nn.Parameter(
            torch.empty((d.vocab_size, d.hidden_size), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.final_norm = nn.Parameter(
            torch.empty((d.hidden_size,), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.hc_head_fn = nn.Parameter(
            torch.empty((d.hc_mult, d.hc_mult * d.hidden_size), dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.empty((1,), dtype=torch.float32, device=device), requires_grad=False
        )
        self.hc_head_base = nn.Parameter(
            torch.empty((d.hc_mult,), dtype=torch.float32, device=device), requires_grad=False
        )
        self.layers = nn.ModuleList([LayerWeights(d, i, device) for i in range(d.num_layers)])

        # Engram lookup & hash state
        self.register_buffer(
            "engram_lookup_table",
            torch.arange(LOOKUP_TABLE_SIZE, dtype=torch.int32, device=device),
            persistent=False,
        )
        self._lookup_table_loaded = False
        self.engram_mults: Optional[torch.Tensor] = None
        self.engram_primes: Optional[torch.Tensor] = None
        self.engram_head_offsets: Optional[torch.Tensor] = None
        self.engram_slots = EngramHistorySlots(device=device)
        self.mrope_state = MRoPEBatchState(device=device)

        # RoPE cos/sin caches & indexer inv_freq (populated in post_load_weights)
        self.sparse_cos_sin: Optional[torch.Tensor] = None
        self.swa_cos_sin: Optional[torch.Tensor] = None
        self.sparse_inv_freq: Optional[torch.Tensor] = None

        max_local_heads = max(d.local_heads(i) for i in range(d.num_layers))
        self.mla_workspace = _MlaWorkspace(device=device, max_local_heads=max_local_heads)

        # Static index buffers for CUDA-graph decode
        self._arange_i32 = torch.arange(_INITIAL_MAX_ROWS, dtype=torch.int32, device=device)
        self._dep_dummy_ids = torch.arange(d.num_experts_per_tok, dtype=torch.int32, device=device)
        self._fwd_stream: Optional[torch.cuda.Stream] = None

        self._prefill_target = Hy4FlashPrefillTarget()
        self._decode_target = Hy4FlashDecodeTarget()

    def post_load_weights(self) -> None:
        d = self.dims
        dev = self.embed_tokens.device
        for lw in self.layers:
            lw.post_load(d)
            if lw.engram is not None and lw.engram.host_table.table is None:
                lw.engram.host_table.fill_zeros()
        if d.engram_layer_ids_0based and self.engram_mults is None:
            _weights._finalize_engram_hash_tables(self)
        rope_len = min(d.max_position_embeddings, _DEFAULT_ROPE_CACHE_LEN)
        self.sparse_cos_sin = build_mrope_cos_sin_cache(
            rope_len, SPARSE_ROPE_THETA, d.qk_rope_head_dim, device=dev
        )
        self.swa_cos_sin = build_mrope_cos_sin_cache(
            rope_len, SWA_ROPE_THETA, d.qk_rope_head_dim, device=dev
        )
        self.sparse_inv_freq = (
            1.0
            / (
                INDEX_ROPE_THETA
                ** (
                    torch.arange(0, d.qk_rope_head_dim, 2, dtype=torch.float32, device=dev)
                    / d.qk_rope_head_dim
                )
            )
        ).contiguous()

    def _ensure_rope_cache(self, max_pos: int) -> None:
        if self.sparse_cos_sin is not None and max_pos < self.sparse_cos_sin.shape[0]:
            return
        new_len = max(max_pos + 1024, _DEFAULT_ROPE_CACHE_LEN)
        dev = self.embed_tokens.device
        d = self.dims
        self.sparse_cos_sin = build_mrope_cos_sin_cache(
            new_len, SPARSE_ROPE_THETA, d.qk_rope_head_dim, device=dev
        )
        self.swa_cos_sin = build_mrope_cos_sin_cache(
            new_len, SWA_ROPE_THETA, d.qk_rope_head_dim, device=dev
        )

    def _select_target(
        self, attn_metadata: AttentionMetadata, num_tokens: int, gen_width: int = 1
    ) -> Hy4FlashPrefillTarget | Hy4FlashDecodeTarget:
        num_contexts = int(getattr(attn_metadata, "num_contexts", 1))
        num_seqs = int(getattr(attn_metadata, "num_seqs", 0))
        if num_contexts == 0 and num_seqs > 0 and num_tokens == num_seqs * gen_width:
            return self._decode_target
        return self._prefill_target

    def resolve_context_position_ids(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        kwargs: Mapping[str, Any],
        *,
        gen_width: int = 1,
    ) -> Optional[torch.Tensor]:
        """Resolve 3D MRoPE ``[3, T]`` positions for context / mixed batches before target dispatch.

        Returns ``position_ids`` unchanged on decode-only steps (zero host work inside CUDA graphs)
        and on pure-text batches (preserving the 1D RoPE fast path).
        """
        num_contexts = int(getattr(attn_metadata, "num_contexts", 0))
        if num_contexts == 0:
            return position_ids
        if position_ids is not None and (
            (position_ids.ndim == 3 and position_ids.shape[0] == 3)
            or (position_ids.ndim == 2 and position_ids.shape[0] == 3)
        ):
            self.mrope_state.consume_ctx_mrope()
            return position_ids

        ctx_mrope = self.mrope_state.consume_ctx_mrope()
        if ctx_mrope is None:
            # Fallback for direct unit-test forwards called without prepare_request_inputs.
            mm_params = kwargs.get("multimodal_params") or []
            if mm_params and len(mm_params) == num_contexts:
                fallback: list[Optional[torch.Tensor]] = []
                has_any = False
                seq_lens_fb = [int(x) for x in attn_metadata.seq_lens[:num_contexts].tolist()]
                cursor_fb = 0
                flat_ids = input_ids.reshape(-1) if input_ids is not None else None
                for r_idx, params in enumerate(mm_params):
                    data = getattr(params, "multimodal_data", None) or {}
                    mrope_cfg = data.get("mrope_config") or {}
                    pos_ids = mrope_cfg.get("mrope_position_ids")
                    slen = seq_lens_fb[r_idx]
                    if pos_ids is None and flat_ids is not None:
                        img_grid = (data.get("image") or {}).get("image_grid_thw")
                        vid_grid = (data.get("video") or {}).get("video_grid_thw")
                        if img_grid is not None or vid_grid is not None:
                            seq_slice = flat_ids[cursor_fb : cursor_fb + slen].detach().cpu()
                            pos_ids, _ = HYV4FlashInputProcessor.get_rope_index(
                                self.pretrained_config,
                                seq_slice,
                                image_grid_thw=img_grid,
                                video_grid_thw=vid_grid,
                            )
                    if pos_ids is not None:
                        has_any = True
                    fallback.append(pos_ids)
                    cursor_fb += slen
                if has_any:
                    ctx_mrope = fallback

        if not ctx_mrope:
            return position_ids

        num_seqs = int(attn_metadata.num_seqs)
        seq_lens = [int(x) for x in attn_metadata.seq_lens[:num_seqs].tolist()]
        cached = [
            int(c) for c in attn_metadata.kv_cache_params.num_cached_tokens_per_seq[:num_seqs]
        ]
        num_ctx_tokens = sum(seq_lens[:num_contexts])
        num_gens = num_seqs - num_contexts
        num_tokens = (
            int(input_ids.reshape(-1).shape[0])
            if input_ids is not None
            else (num_ctx_tokens + num_gens * gen_width)
        )
        dev = (
            input_ids.device
            if input_ids is not None
            else (position_ids.device if position_ids is not None else self._device)
        )

        resolved = torch.empty((3, num_tokens), dtype=torch.int32, device=dev)
        cursor = 0
        for r_idx in range(num_contexts):
            slen = seq_lens[r_idx]
            c_len = cached[r_idx]
            pos_3d = ctx_mrope[r_idx] if r_idx < len(ctx_mrope) else None
            if pos_3d is not None:
                seg = pos_3d[:, 0, c_len : c_len + slen]
                if seg.device != dev or seg.dtype != torch.int32:
                    seg = seg.to(device=dev, dtype=torch.int32, non_blocking=True)
                resolved[:, cursor : cursor + slen].copy_(seg)
            else:
                text_pos = torch.arange(c_len, c_len + slen, dtype=torch.int32, device=dev)
                resolved[:, cursor : cursor + slen].copy_(text_pos.unsqueeze(0).expand(3, -1))
            cursor += slen

        if num_gens > 0 and cursor < num_tokens:
            gen_tokens = num_tokens - cursor
            needed_arange = max(num_seqs, gen_width)
            if needed_arange > self._arange_i32.shape[0]:
                self._arange_i32 = torch.arange(needed_arange, dtype=torch.int32, device=dev)
            if gen_width == 1 and gen_tokens == num_gens:
                gen_req = self._arange_i32[:num_gens] + num_contexts
            else:
                gen_req = (
                    (self._arange_i32[:num_gens] + num_contexts)
                    .unsqueeze(1)
                    .expand(num_gens, gen_width)
                    .reshape(gen_tokens)
                )
            if position_ids is not None:
                gen_base = position_ids.reshape(-1)[cursor:num_tokens].to(
                    device=dev, dtype=torch.int32
                )
            else:
                gen_kv_lens = attn_metadata.kv_lens_cuda[num_contexts:num_seqs].to(torch.int32)
                gen_base = (
                    gen_kv_lens.unsqueeze(1)
                    - gen_width
                    + self._arange_i32[:gen_width].unsqueeze(0)
                ).reshape(gen_tokens)
            gen_deltas = self.mrope_state.req_delta.index_select(0, gen_req)
            gen_pos = (gen_base + gen_deltas).clamp(min=0)
            resolved[:, cursor:num_tokens].copy_(gen_pos.unsqueeze(0).expand(3, -1))

        return resolved

    def _build_step(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        is_decode: bool,
        gen_width: int = 1,
        defer_engram_commit: bool = False,
        capture_topk_map: Optional[Mapping[int, int]] = None,
        capture_gather_ids: Optional[torch.Tensor] = None,
    ) -> _StepInputs:
        d = self.dims
        ids = input_ids.reshape(-1) if input_ids is not None else None
        if ids is not None:
            num_tokens = int(ids.shape[0])
            dev = ids.device
        else:
            assert inputs_embeds is not None
            num_tokens = int(inputs_embeds.shape[0])
            dev = inputs_embeds.device

        ctx_end_positions: Optional[torch.Tensor] = None
        if is_decode:
            num_seqs = int(attn_metadata.num_seqs)
            needed_arange = max(num_seqs, gen_width, num_tokens)
            if needed_arange > self._arange_i32.shape[0]:
                self._arange_i32 = torch.arange(needed_arange, dtype=torch.int32, device=dev)
            kv_lens = attn_metadata.kv_lens_cuda[:num_seqs].to(torch.int32)
            if gen_width == 1:
                req_indices = self._arange_i32[:num_tokens]
                kv_positions = kv_lens - 1
            else:
                req_indices = (
                    self._arange_i32[:num_seqs]
                    .unsqueeze(1)
                    .expand(num_seqs, gen_width)
                    .reshape(num_tokens)
                    .contiguous()
                )
                kv_positions = (
                    kv_lens.unsqueeze(1) - gen_width + self._arange_i32[:gen_width].unsqueeze(0)
                ).reshape(num_tokens).contiguous()
        else:
            num_seqs = int(attn_metadata.num_seqs)
            num_contexts = int(getattr(attn_metadata, "num_contexts", num_seqs))
            num_gens = num_seqs - num_contexts
            seq_lens = [int(x) for x in attn_metadata.seq_lens[:num_seqs].tolist()]
            cached = [
                int(c) for c in attn_metadata.kv_cache_params.num_cached_tokens_per_seq[:num_seqs]
            ]
            if gen_width == 1 and not defer_engram_commit:
                req_host = np.empty(num_tokens, dtype=np.int32)
                pos_host = np.empty(num_tokens, dtype=np.int32)
                cursor = 0
                for r_idx, (slen, c_len) in enumerate(zip(seq_lens, cached)):
                    req_host[cursor : cursor + slen] = r_idx
                    pos_host[cursor : cursor + slen] = np.arange(c_len, c_len + slen, dtype=np.int32)
                    cursor += slen
                assert cursor == num_tokens, f"sum(seq_lens)={cursor} != num_tokens={num_tokens}"
                req_indices = torch.from_numpy(req_host).to(dev, non_blocking=True)
                kv_positions = torch.from_numpy(pos_host).to(dev, non_blocking=True)
            else:
                ctx_seq_lens = seq_lens[:num_contexts]
                ctx_cached = cached[:num_contexts]
                num_ctx_tokens = sum(ctx_seq_lens)
                ctx_req_host = np.empty(num_ctx_tokens, dtype=np.int32)
                ctx_pos_host = np.empty(num_ctx_tokens, dtype=np.int32)
                ctx_end_host = np.empty(num_contexts, dtype=np.int32)
                cursor = 0
                for r_idx, (slen, c_len) in enumerate(zip(ctx_seq_lens, ctx_cached)):
                    ctx_req_host[cursor : cursor + slen] = r_idx
                    ctx_pos_host[cursor : cursor + slen] = np.arange(
                        c_len, c_len + slen, dtype=np.int32
                    )
                    ctx_end_host[r_idx] = c_len + slen
                    cursor += slen
                ctx_end_positions = torch.from_numpy(ctx_end_host).to(dev, non_blocking=True)
                ctx_req = torch.from_numpy(ctx_req_host).to(dev, non_blocking=True)
                ctx_pos = torch.from_numpy(ctx_pos_host).to(dev, non_blocking=True)
                if num_gens > 0:
                    needed_arange = max(num_seqs, gen_width)
                    if needed_arange > self._arange_i32.shape[0]:
                        self._arange_i32 = torch.arange(needed_arange, dtype=torch.int32, device=dev)
                    gen_tokens = num_tokens - num_ctx_tokens
                    assert gen_tokens == num_gens * gen_width, (
                        f"gen_tokens={gen_tokens} != num_gens({num_gens}) * gen_width({gen_width})"
                    )
                    gen_req = (
                        (self._arange_i32[:num_gens] + num_contexts)
                        .unsqueeze(1)
                        .expand(num_gens, gen_width)
                        .reshape(gen_tokens)
                    )
                    # Derive gen KV positions on GPU from device-corrected kv_lens_cuda
                    # so overlap-scheduled mixed steps stay exact without host syncs.
                    gen_kv_lens = attn_metadata.kv_lens_cuda[num_contexts:num_seqs].to(torch.int32)
                    gen_pos = (
                        gen_kv_lens.unsqueeze(1)
                        - gen_width
                        + self._arange_i32[:gen_width].unsqueeze(0)
                    ).reshape(gen_tokens)
                    req_indices = torch.cat((ctx_req, gen_req), dim=0).contiguous()
                    kv_positions = torch.cat((ctx_pos, gen_pos), dim=0).contiguous()
                else:
                    assert num_ctx_tokens == num_tokens, (
                        f"num_ctx_tokens={num_ctx_tokens} != num_tokens={num_tokens}"
                    )
                    req_indices = ctx_req
                    kv_positions = ctx_pos
                if capture_topk_map is not None and capture_gather_ids is None:
                    # Fallback gather_ids when caller omits spec_metadata.gather_ids (unit tests).
                    g_host = []
                    off = 0
                    for slen in ctx_seq_lens:
                        off += slen
                        g_host.append(off - 1)
                    if num_gens > 0:
                        g_host.extend(range(num_ctx_tokens, num_tokens))
                    capture_gather_ids = torch.tensor(g_host, dtype=torch.int64, device=dev)

        if position_ids is not None and position_ids.ndim == 3 and position_ids.shape[0] == 3:
            rope_positions = (
                position_ids[:, 0, :num_tokens].clamp(min=0).to(torch.int32).contiguous()
            )
        elif position_ids is not None and position_ids.ndim == 2 and position_ids.shape[0] == 3:
            rope_positions = position_ids[:, :num_tokens].clamp(min=0).to(torch.int32).contiguous()
        else:
            req_deltas = self.mrope_state.req_delta.index_select(0, req_indices)
            if position_ids is None:
                rope_positions = (kv_positions + req_deltas).clamp(min=0)
            else:
                rope_positions = (
                    position_ids.reshape(-1)[:num_tokens].to(torch.int32) + req_deltas
                ).clamp(min=0).contiguous()

        if not is_decode and num_tokens > 0 and not torch.cuda.is_current_stream_capturing():
            max_p = int(rope_positions.max().item())
            self._ensure_rope_cache(max_p)

        # Resolve sparse and SWA block tables from KVCacheManagerV2
        kvm: Hy4FlashKVCacheManager = attn_metadata.kv_cache_manager
        block_offsets = attn_metadata.kv_cache_block_offsets
        sparse_bt = None
        swa_bt = None
        for i in range(d.num_layers):
            if d.is_sparse_layer[i] and sparse_bt is None:
                sparse_pool = kvm.pool_index_for_layer(i)
                sparse_bt = block_offsets[sparse_pool, :, 0, :]
            elif (not d.is_sparse_layer[i]) and swa_bt is None:
                swa_pool = kvm.pool_index_for_layer(i)
                swa_bt = block_offsets[swa_pool, :, 0, :]
            if sparse_bt is not None and swa_bt is not None:
                break

        # Precompute SWA causal sliding-window indices once for all 30 SWA layers.
        swa_indices = None
        swa_lengths = None
        if swa_bt is not None and num_tokens > 0:
            swa_indices = swa_window_indices(
                kv_positions,
                swa_bt,
                req_indices,
                tokens_per_block=TOKENS_PER_BLOCK,
                window_size=d.sliding_window,
                cyclic_window_size=0,
            )
            raw_swa_len = (kv_positions + 1).clamp(min=0, max=d.sliding_window).to(torch.int32)
            swa_lengths = raw_swa_len.clamp(min=1)
            bad_first = (raw_swa_len <= 0) | (swa_indices[:, 0] < 0)
            swa_indices[:, 0] = torch.where(bad_first, 0, swa_indices[:, 0])

        # Precompute Engram n-gram hashes once for all 4 Engram layers (visual tokens
        # [image_token_id=120120, video_token_id=120124] are masked to zero in engram_hash_lookback).
        engram_hash_ids = None
        engram_mask = None
        if d.engram_layer_ids_0based and num_tokens > 0 and ids is not None:
            safe_pos = kv_positions.clamp(min=0)
            engram_hash_ids, engram_mask = engram_hash_lookback(
                ids,
                safe_pos,
                req_indices,
                self.engram_slots.req_slot,
                self.engram_lookup_table,
                self.engram_slots.hist,
                self.engram_mults,
                self.engram_primes,
                pad_id=d.engram_pad_id,
                image_token_id=d.image_token_id,
                video_token_id=d.video_token_id,
                head_offsets=self.engram_head_offsets,
                layer_major=True,
                update_history=not defer_engram_commit,
            )

        # Under dep4 (attention DP), pad each rank's tokens up to max(all_rank_num_tokens)
        # so MoE allgather/reducescatter run in their uniform sizes=None form.
        dp_pad_rows = 0
        if d.attn_dp and d.world_size > 1:
            all_counts = getattr(attn_metadata, "all_rank_num_tokens", None)
            if all_counts is not None:
                max_t = max(int(c) for c in all_counts)
                dp_pad_rows = max(0, max_t - num_tokens)

        captured_indices = (
            [None] * len(capture_topk_map) if capture_topk_map is not None else None
        )
        captured_lengths = (
            [None] * len(capture_topk_map) if capture_topk_map is not None else None
        )

        return _StepInputs(
            num_tokens=num_tokens,
            req_indices=req_indices,
            kv_positions=kv_positions,
            rope_positions=rope_positions,
            sparse_bt=sparse_bt,
            swa_bt=swa_bt,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            engram_hash_ids=engram_hash_ids,
            engram_mask=engram_mask,
            dp_pad_rows=dp_pad_rows,
            gen_width=gen_width,
            ctx_end_positions=ctx_end_positions,
            engram_deferred_commit=defer_engram_commit,
            capture_topk_map=capture_topk_map,
            capture_gather_ids=capture_gather_ids,
            captured_topk_indices=captured_indices,
            captured_topk_lengths=captured_lengths,
        )

    def _run_engram(
        self, lw: LayerWeights, hidden_streams: torch.Tensor, step: _StepInputs
    ) -> torch.Tensor:
        d = self.dims
        ew = lw.engram
        assert ew is not None and step.engram_hash_ids is not None
        local_ids = step.engram_hash_ids[
            :, ew.slot, d.engram_head_start : d.engram_head_end
        ]
        engram_emb = engram_uva_gather_norm(
            ew.host_table.table,
            ew.host_table.row_scales,
            local_ids,
            ew.lookup_per_head_norms,
            eps=ENGRAM_NORM_EPS,
            row_offset=0,
        )
        # fused_kv_bias holds real bias on attn_rank==0 and zeros on attn_rank>0,
        # so AllReduce sums the bias exactly once across TP ranks.
        kv = cublas_mm(engram_emb, ew.fused_kv_weight.t(), bias=ew.fused_kv_bias)
        if d.attn_tp > 1:
            kv = self.comm.allreduce(kv)
        return engram_gated_combine(
            hidden_streams,
            kv,
            ew.norm_key_weight,
            ew.norm_query_weight,
            ew.unified_pre_gamma,
            ew.unified_per_hc_scales,
            token_mask=step.engram_mask,
            eps=ENGRAM_COMBINE_EPS,
        )

    def _run_attention(
        self,
        lw: LayerWeights,
        h_norm: torch.Tensor,
        step: _StepInputs,
        kvm: Hy4FlashKVCacheManager,
    ) -> torch.Tensor:
        d = self.dims
        t = step.num_tokens
        h_local = lw.local_heads
        dev = h_norm.device

        # 1. Latent projections q_a and kv_a
        q_a = cublas_mm(h_norm, lw.q_a_proj.t())
        q_resid = flashinfer_rmsnorm(q_a, lw.q_a_layernorm, d.rms_norm_eps)
        kv_a = cublas_mm(h_norm, lw.kv_a_proj.t())
        flashinfer_rmsnorm(
            kv_a[:, : d.kv_lora_rank],
            lw.kv_a_layernorm,
            d.rms_norm_eps,
            out=kv_a[:, : d.kv_lora_rank],
        )

        # 2. q_b_proj and output linear_gate (BF16 on layer 0, FP8 128x128 on layers 1..41)
        if lw.is_fp8_attn:
            q_resid_fp8, q_resid_scale = fp8_quantize_1x128(q_resid)
            q_b = fp8_blockwise_gemm(q_resid_fp8, lw.q_b_proj, q_resid_scale, lw.q_b_proj_scale)
            h_norm_fp8, h_norm_scale = fp8_quantize_1x128(h_norm)
            gate_states = fp8_blockwise_gemm(
                h_norm_fp8, lw.linear_gate, h_norm_scale, lw.linear_gate_scale
            )
        else:
            q_b = cublas_mm(q_resid, lw.q_b_proj.t())
            gate_states = cublas_mm(h_norm, lw.linear_gate.t())

        # 3. Absorb q_nope [T, H_local, 192] -> [T, H_local, 512] via bmm_out
        q_b_3d = q_b.view(t, h_local, d.qk_nope_head_dim + d.qk_rope_head_dim)
        q_nope = q_b_3d[:, :, : d.qk_nope_head_dim]
        q_pe = q_b_3d[:, :, d.qk_nope_head_dim :]
        q_absorbed = torch.empty(
            (t, h_local, d.kv_lora_rank + d.qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        bmm_out(
            q_nope.transpose(0, 1),
            lw.w_uk,
            out=q_absorbed[:, :, : d.kv_lora_rank].transpose(0, 1),
        )
        q_absorbed[:, :, d.kv_lora_rank :].copy_(q_pe)

        # 4. Fused MRoPE + paged KV append (+ optional FP8 Q quantization for kv_fp8)
        kv_4d = kvm.get_kv_cache_4d(lw.layer_idx)
        kv_is_fp8 = kv_4d.dtype == torch.float8_e4m3fn
        bt = step.sparse_bt if lw.is_sparse else step.swa_bt
        cos_sin = self.sparse_cos_sin if lw.is_sparse else self.swa_cos_sin
        q_out = (
            torch.empty(q_absorbed.shape, dtype=torch.float8_e4m3fn, device=dev)
            if kv_is_fp8
            else None
        )
        q_attn, _ = mla_mrope_kv_append(
            q_absorbed,
            kv_a,
            step.rope_positions,
            cos_sin,
            kv_4d,
            bt,
            step.req_indices,
            step.kv_positions,
            q_out=q_out,
            cyclic_kv_cache_len=0,
        )

        # 5. Sparse IndexPool selection or precomputed SWA sliding-window indices
        if lw.is_sparse:
            iw = lw.indexer
            assert iw is not None and step.sparse_bt is not None
            idx_q = cublas_mm(q_resid, iw.query_proj.t()).view(
                t, d.index_n_heads, d.index_head_dim
            )
            tk_hw = cublas_mm(h_norm, iw.tk_hw_weight.t())
            token_keys = flashinfer_rmsnorm(
                tk_hw[:, : d.index_head_dim].contiguous(), iw.token_key_norm, d.rms_norm_eps
            )
            head_weights = tk_hw[:, d.index_head_dim :]
            raw_k, grp_k, grp_s, grp_pos, kv_to_idx_div = kvm.get_indexpool_views(lw.layer_idx)
            idx_bt = (
                step.sparse_bt
                if kv_to_idx_div == 1
                else torch.where(step.sparse_bt >= 0, step.sparse_bt // kv_to_idx_div, -1)
            )
            idx_q_rot = indexpool_update(
                idx_q,
                token_keys,
                step.kv_positions,
                step.rope_positions,
                step.req_indices,
                idx_bt,
                raw_k,
                grp_k,
                grp_s,
                iw.key_value_proj,
                iw.key_gate_proj,
                iw.intra_group_ape,
                iw.key_norm,
                self.sparse_inv_freq,
                group_pos_cache=grp_pos,
                q_out=idx_q,
                eps=d.rms_norm_eps,
            )
            attn_indices, raw_lengths = indexpool_select(
                idx_q_rot,
                head_weights,
                step.kv_positions,
                step.req_indices,
                idx_bt,
                grp_k,
                grp_s,
                kv_block_tables=step.sparse_bt,
                tokens_per_block=TOKENS_PER_BLOCK,
            )
            # Enforce FlashinferSparseMla strict invariant on padded rows: lengths >= 1, col 0 >= 0.
            attn_lengths = raw_lengths.clamp(min=1)
            bad_first = (raw_lengths <= 0) | (attn_indices[:, 0] < 0)
            attn_indices[:, 0] = torch.where(bad_first, 0, attn_indices[:, 0])
            if step.capture_topk_map is not None:
                cap_slot = step.capture_topk_map.get(lw.layer_idx)
                if cap_slot is not None:
                    assert step.captured_topk_indices is not None
                    assert step.captured_topk_lengths is not None
                    if step.capture_gather_ids is None:
                        step.captured_topk_indices[cap_slot] = attn_indices
                        step.captured_topk_lengths[cap_slot] = attn_lengths
                    else:
                        step.captured_topk_indices[cap_slot] = attn_indices.index_select(
                            0, step.capture_gather_ids
                        )
                        step.captured_topk_lengths[cap_slot] = attn_lengths.index_select(
                            0, step.capture_gather_ids
                        )
        else:
            attn_indices = step.swa_indices
            attn_lengths = step.swa_lengths

        # 6. FlashInfer TRTLLM-GEN sparse MLA with native FP32 learnable sinks
        ws, cnt = self.mla_workspace.ensure_rows(t, h_local)
        attn_latent = flashinfer_sparse_mla(
            q_attn,
            kv_4d,
            attn_indices,
            attn_lengths,
            ws,
            cnt,
            bmm1_scale=DEFAULT_SOFTMAX_SCALE,
            bmm2_scale=1.0,
            sinks=lw.learnable_sink_param,
            return_lse=False,
        )

        # 7. Expand V via bmm_out -> sigmoid_gate_mul -> o_proj -> TP AllReduce -> post_proj_norm
        attn_v = torch.empty((t, h_local, d.v_head_dim), dtype=torch.bfloat16, device=dev)
        bmm_out(attn_latent.transpose(0, 1), lw.w_uv, out=attn_v.transpose(0, 1))
        attn_v_2d = attn_v.reshape(t, h_local * d.v_head_dim)
        gated = sigmoid_gate_mul(attn_v_2d, gate_states)

        if lw.is_fp8_attn:
            gated_fp8, gated_scale = fp8_quantize_1x128(gated)
            attn_out = fp8_blockwise_gemm(gated_fp8, lw.o_proj, gated_scale, lw.o_proj_scale)
        else:
            attn_out = cublas_mm(gated, lw.o_proj.t())

        if d.attn_tp > 1:
            attn_out = self.comm.allreduce(attn_out)
        return flashinfer_rmsnorm(attn_out, lw.post_proj_norm, d.rms_norm_eps)

    def _run_mlp(
        self, lw: LayerWeights, h_mlp_norm: torch.Tensor, step: _StepInputs
    ) -> torch.Tensor:
        d = self.dims
        t = step.num_tokens
        dev = h_mlp_norm.device

        if not lw.is_moe:
            # Layer 0 BF16 dense FFN
            gu = cublas_mm(h_mlp_norm, lw.dense_gate_up.t())
            act = flashinfer_silu_and_mul(gu)
            mlp_out = cublas_mm(act, lw.dense_down.t())
            if d.attn_tp > 1:
                mlp_out = self.comm.allreduce(mlp_out)
            return flashinfer_rmsnorm(mlp_out, lw.post_mlp_norm, d.rms_norm_eps)

        # Layers 1..41 LatentMoE + BF16 shared expert
        router_logits = cublas_mm(h_mlp_norm, lw.router_weight.t(), out_dtype=torch.float32)
        routed_in = cublas_mm(h_mlp_norm, lw.routed_down_proj.t())
        shared_gu = cublas_mm(h_mlp_norm, lw.shared_gate_up.t())
        shared_act = flashinfer_silu_and_mul(shared_gu)
        shared_out = cublas_mm(shared_act, lw.shared_down.t())

        if not d.attn_dp:
            routed_fp8, routed_scale = fp8_quantize_1x128(routed_in)
            routed_out = fp8_block_scale_moe_runner(
                router_logits,
                lw.router_bias,
                routed_fp8,
                routed_scale,
                lw.experts_gemm1,
                lw.experts_gemm1_scale,
                lw.experts_gemm2,
                lw.experts_gemm2_scale,
                d.n_routed_experts,
                d.num_experts_per_tok,
                0,
                1,
                1,
                d.local_expert_inter,
                d.local_expert_offset,
                d.local_num_experts,
                d.routed_scaling_factor,
                ROUTING_DEEPSEEK_V3,
                gemm1_clamp_limit=d.swiglu_limit,
            )
            # Combine linear routed_up + shared_out before one TP AllReduce.
            routed_up = cublas_mm(routed_out, lw.routed_up_proj.t())
            combined = routed_up + shared_out
            if d.attn_tp > 1:
                combined = self.comm.allreduce(combined)
            return flashinfer_rmsnorm(combined, lw.post_mlp_norm, d.rms_norm_eps)

        # Attention DP (dep4): pre-route with noaux_tc_op, uniform allgather, run local EP
        # experts, reducescatter back, project up, add replicated shared expert.
        topk_w, topk_ids = noaux_tc_op(
            router_logits, lw.router_bias, 1, 1, d.num_experts_per_tok, d.routed_scaling_factor
        )
        pad = step.dp_pad_rows
        if pad > 0:
            routed_in_send = F.pad(routed_in, (0, 0, 0, pad))
            topk_w_send = F.pad(topk_w, (0, 0, 0, pad))
            pad_ids = self._dep_dummy_ids.unsqueeze(0).expand(pad, -1)
            topk_ids_send = torch.cat([topk_ids, pad_ids], dim=0)
        else:
            routed_in_send = routed_in
            topk_w_send = topk_w
            topk_ids_send = topk_ids

        routed_all = self.comm.allgather(routed_in_send)
        ids_all = self.comm.allgather(topk_ids_send)
        w_all = self.comm.allgather(topk_w_send).to(torch.bfloat16)

        routed_fp8, routed_scale = fp8_quantize_1x128(routed_all)
        routed_out_all = fp8_block_scale_moe_runner(
            None,
            None,
            routed_fp8,
            routed_scale,
            lw.experts_gemm1,
            lw.experts_gemm1_scale,
            lw.experts_gemm2,
            lw.experts_gemm2_scale,
            d.n_routed_experts,
            d.num_experts_per_tok,
            0,
            1,
            1,
            d.local_expert_inter,
            d.local_expert_offset,
            d.local_num_experts,
            None,
            ROUTING_DEEPSEEK_V3,
            topk_weights=w_all,
            topk_ids=ids_all,
            gemm1_clamp_limit=d.swiglu_limit,
            use_dp=True,
        )
        routed_out_local = self.comm.reducescatter(routed_out_all)[:t].contiguous()
        routed_up = cublas_mm(routed_out_local, lw.routed_up_proj.t())
        return flashinfer_rmsnorm(routed_up + shared_out, lw.post_mlp_norm, d.rms_norm_eps)

    def _run_layers(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor],
        step: _StepInputs,
    ) -> torch.Tensor:
        d = self.dims
        t = step.num_tokens
        if t == 0:
            dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
            return torch.empty((0, d.hidden_size), dtype=torch.bfloat16, device=dev)

        x0 = (
            inputs_embeds.to(torch.bfloat16)
            if inputs_embeds is not None
            else F.embedding(input_ids.reshape(-1), self.embed_tokens)
        )
        hidden_streams = x0.unsqueeze(1).expand(t, d.hc_mult, d.hidden_size).contiguous()
        kvm: Hy4FlashKVCacheManager = attn_metadata.kv_cache_manager

        pending_mlp_out: Optional[torch.Tensor] = None
        pending_mlp_post: Optional[torch.Tensor] = None

        for layer_idx in range(d.num_layers):
            lw: LayerWeights = self.layers[layer_idx]
            if lw.engram is not None and step.engram_hash_ids is not None:
                # Engram updates hidden_streams prior to attn iHC pre-mapping.
                assert pending_mlp_out is None
                hidden_streams = self._run_engram(lw, hidden_streams, step)
                post_attn, h_attn = ihc_pre(
                    hidden_streams,
                    lw.hc_attn_fn,
                    lw.hc_attn_scale,
                    lw.hc_attn_base,
                    hc_magnitude=d.hc_magnitude,
                    hc_eps=d.hc_eps,
                    rms_norm_eps=d.rms_norm_eps,
                )
            elif pending_mlp_out is not None:
                hidden_streams, post_attn, h_attn = ihc_pre_post(
                    hidden_streams,
                    pending_mlp_out,
                    pending_mlp_post,
                    lw.hc_attn_fn,
                    lw.hc_attn_scale,
                    lw.hc_attn_base,
                    hc_magnitude=d.hc_magnitude,
                    hc_eps=d.hc_eps,
                    rms_norm_eps=d.rms_norm_eps,
                )
                pending_mlp_out = None
                pending_mlp_post = None
            else:
                post_attn, h_attn = ihc_pre(
                    hidden_streams,
                    lw.hc_attn_fn,
                    lw.hc_attn_scale,
                    lw.hc_attn_base,
                    hc_magnitude=d.hc_magnitude,
                    hc_eps=d.hc_eps,
                    rms_norm_eps=d.rms_norm_eps,
                )

            h_norm = flashinfer_rmsnorm(h_attn, lw.input_layernorm, d.rms_norm_eps)
            attn_out = self._run_attention(lw, h_norm, step, kvm)

            # Always fuse attn post-iHC with this layer's MLP pre-iHC.
            hidden_streams, post_mlp, h_mlp = ihc_pre_post(
                hidden_streams,
                attn_out,
                post_attn,
                lw.hc_mlp_fn,
                lw.hc_mlp_scale,
                lw.hc_mlp_base,
                hc_magnitude=d.hc_magnitude,
                hc_eps=d.hc_eps,
                rms_norm_eps=d.rms_norm_eps,
            )
            h_mlp_norm = flashinfer_rmsnorm(h_mlp, lw.post_attention_layernorm, d.rms_norm_eps)
            mlp_out = self._run_mlp(lw, h_mlp_norm, step)

            next_is_engram = (layer_idx + 1) in d.engram_layer_to_slot
            if layer_idx == d.num_layers - 1 or next_is_engram:
                hidden_streams = ihc_post(hidden_streams, mlp_out, post_mlp)
                pending_mlp_out = None
                pending_mlp_post = None
            else:
                pending_mlp_out = mlp_out
                pending_mlp_post = post_mlp

        collapsed = ihc_head(
            hidden_streams,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            hc_eps=d.hc_eps,
            rms_norm_eps=d.rms_norm_eps,
        )
        return flashinfer_rmsnorm(collapsed, self.final_norm, d.rms_norm_eps)

    def forward_with_step(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        lora_params: Optional[dict] = None,
        *,
        gen_width: int = 1,
        defer_engram_commit: bool = False,
        capture_topk_map: Optional[Mapping[int, int]] = None,
        capture_gather_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, _StepInputs]:
        if lora_params is not None:
            raise NotImplementedError("hy4_flash_fp8__sm_103__unified does not support LoRA")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("One of input_ids or inputs_embeds must be provided")
        if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            self._fwd_stream = torch.cuda.current_stream()
        num_tokens = (
            int(inputs_embeds.shape[0])
            if inputs_embeds is not None
            else int(input_ids.reshape(-1).shape[0])
        )
        target = self._select_target(attn_metadata, num_tokens, gen_width=gen_width)
        return target.forward(
            self,
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds,
            gen_width=gen_width,
            defer_engram_commit=defer_engram_commit,
            capture_topk_map=capture_topk_map,
            capture_gather_ids=capture_gather_ids,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        lora_params: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        hidden, _ = self.forward_with_step(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds,
            lora_params,
        )
        return hidden


class ModelingV2Hy4FlashFp8Sm103Unified(
    DecoderModelForCausalLM[Hy4FlashFp8Sm103UnifiedCore, PretrainedConfig],
    MultimodalModelMixin,
):
    """Outer ModelingV2 shell for ``HYV4FlashForConditionalGeneration`` on SM_103."""

    step_targets = (Hy4FlashPrefillTarget, Hy4FlashDecodeTarget)
    moe_impls_honored = frozenset({"trtllm.trtllm_gen.fused_moe.fp8_block_scales"})
    runtime_hooks = RuntimeHooks(kv_cache_manager_cls=Hy4FlashKVCacheManager)

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict:
        del llm_args
        return {"kv_cache_config": {"tokens_per_block": TOKENS_PER_BLOCK}}

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> str:
        """Hy4FlashKVCacheManager extends KVCacheManagerV2 and requires the Python NIXL transceiver."""
        del pretrained_config
        return "PYTHON"

    def __init__(self, model_config: ModelConfig) -> None:
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability()
            refused = hy4_flash_model_refused(model_config, cc, pin_num_layers=False)
            if refused:
                raise NoTarget(
                    f"hy4_flash_fp8__sm_103__unified refused direct construction: {'; '.join(refused)}"
                )
        core = Hy4FlashFp8Sm103UnifiedCore(model_config)
        super().__init__(
            core,
            config=model_config,
            hidden_size=core.dims.hidden_size,
            vocab_size=core.dims.vocab_size,
        )
        # Replace default V1 LMHead with FP32-out catalog cublas_mm + allgather head.
        self.lm_head = _Fp32OutLMHead(core.dims, core.comm, core.embed_tokens.device)
        # Bundled DFly2 speculative decoding runs fused inside forward (no external spec_worker).
        self.spec_config = getattr(model_config, "spec_config", None)
        self.spec_worker = None
        self.draft_model = None
        self.dfly: Optional[Hy4FlashDFlyDrafter] = (
            Hy4FlashDFlyDrafter(core.dims, self.spec_config, core.embed_tokens.device)
            if self.spec_config is not None
            else None
        )
        # 27-layer SigLIP2-like vision encoder + 2x2 RMSNorm/MLP merger (skipped when disabled).
        disable_mm_encoder = bool(getattr(model_config, "disable_mm_encoder", False))
        vision_cfg = getattr(model_config.pretrained_config, "vision_config", None)
        self.vision_tower: Optional[Hy4FlashVisionTower] = (
            Hy4FlashVisionTower(
                vision_cfg,
                dtype=torch.bfloat16,
                device=core.embed_tokens.device,
            )
            if (not disable_mm_encoder and vision_cfg is not None)
            else None
        )
        self._vit_weights_loaded: bool = False
        self._mm_token_ids_value: tuple[int, int] = (
            core.dims.image_token_id,
            core.dims.video_token_id,
        )
        self._mm_token_ids_cache: Optional[torch.Tensor] = None

    @property
    def language_model(self) -> nn.Module:
        return self

    @property
    def mm_encoder(self) -> Optional[Hy4FlashVisionTower]:
        return self.vision_tower

    @property
    def dtype(self) -> torch.dtype:
        return self.model.embed_tokens.dtype

    @property
    def embedding_dim(self) -> int:
        return self.model.dims.hidden_size

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.dtype

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        """In-vocab visual placeholder token IDs ``[image_token_id, video_token_id]``."""
        if self._mm_token_ids_cache is None:
            self._mm_token_ids_cache = torch.tensor(self._mm_token_ids_value, dtype=torch.int32)
        return self._mm_token_ids_cache

    @property
    def multimodal_data_device_paths(self) -> list[str]:
        """``multimodal_data`` tensor paths moved to CUDA; ``*_grid_thw`` stay on host."""
        return list(_vision.DEVICE_PATHS)

    def encode_multimodal_inputs(self, multimodal_params) -> torch.Tensor:
        return _vision.encode_multimodal_params(self.vision_tower, multimodal_params)

    def validate_multimodal_request_data(self, mm_data: dict) -> None:
        _vision.validate_multimodal_request_data(self.vision_tower, mm_data)

    def set_guided_decoder(self, guided_decoder) -> bool:
        del guided_decoder
        return False

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        _weights.load_checkpoint_into_model(self, checkpoint_dir)

    def load_weights(self, weights: Mapping[str, torch.Tensor], *args, **kwargs) -> None:
        del args, kwargs
        _weights.load_state_dict_into_model(self, weights)

    def load_dummy_weights(self) -> None:
        _weights.load_dummy_weights(self)

    def post_load_weights(self) -> None:
        self.model.post_load_weights()
        if self.dfly is not None:
            self.dfly.post_load()
        if self.vision_tower is not None:
            self.vision_tower.post_load_weights()
            if self.vision_tower.device.type == "cuda" and self._vit_weights_loaded:
                self.vision_tower.warm_up()

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Optional[dict] = None,
        **kwargs,
    ):
        # Apply multimodal embedding scatter and 3D MRoPE context position resolution BEFORE
        # branching to self.dfly so image/video prompts work identically with and without DFlash.
        vision_tower = getattr(self, "vision_tower", None)
        mm_result = _vision.multimodal_embeds(
            vision_tower,
            kwargs,
            input_ids=input_ids,
            mm_token_ids=(
                self.model.dims.image_token_id,
                self.model.dims.video_token_id,
            ),
        )
        if mm_result is not None:
            mm_rows, mm_token_indices = mm_result
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError(
                        "Multimodal forward requires input_ids or inputs_embeds"
                    )
                inputs_embeds = F.embedding(
                    input_ids.reshape(-1), self.model.embed_tokens
                )
            else:
                inputs_embeds = inputs_embeds.to(torch.bfloat16).clone()
            inputs_embeds.index_copy_(0, mm_token_indices, mm_rows.to(inputs_embeds.dtype))

        is_dfly_step = self.dfly is not None and spec_metadata is not None
        gen_width = int(spec_metadata.runtime_draft_len) + 1 if is_dfly_step else 1
        position_ids = self.model.resolve_context_position_ids(
            attn_metadata,
            input_ids,
            position_ids,
            kwargs,
            gen_width=gen_width,
        )

        if not is_dfly_step:
            return super().forward(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                return_context_logits=return_context_logits,
                lora_params=lora_params,
                **kwargs,
            )
        if input_ids is None:
            raise ValueError("DFly2 speculative forward requires input_ids")
        draft_len = int(spec_metadata.runtime_draft_len)
        num_contexts = int(getattr(attn_metadata, "num_contexts", 0))
        raw_gather = getattr(spec_metadata, "gather_ids", None)
        gather_ids = (
            raw_gather.to(torch.int64)
            if (num_contexts > 0 and raw_gather is not None)
            else None
        )
        hidden_states, step = self.model.forward_with_step(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            lora_params=lora_params,
            gen_width=gen_width,
            defer_engram_commit=(draft_len > 0),
            capture_topk_map=self.dfly.target_layer_to_slot,
            capture_gather_ids=gather_ids,
        )
        return self.dfly.verify_and_draft(
            input_ids=input_ids,
            hidden_states=hidden_states,
            step=step,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            core=self.model,
            lm_head=self.lm_head,
        )

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids
    ) -> None:
        del promoted_context_request_ids
        stream = self.model._fwd_stream
        kvm = getattr(attn_metadata, "kv_cache_manager", None)
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            self.model.engram_slots.on_step(
                scheduled_requests,
                kvm,
                self.model.engram_lookup_table,
                self.model.dims.engram_pad_id,
            )
            self.model.mrope_state.on_step(scheduled_requests, kvm)

    def prepare_disagg_generation_request(self, request) -> None:
        """Clear any stale Engram/MRoPE state for a transferred request so ``on_step`` seeds fresh."""
        self.model.engram_slots.release(request.py_request_id)
        self.model.mrope_state.release(request.py_request_id)

    def release_request_state(self, request_id: int) -> None:
        self.model.engram_slots.release(request_id)
        self.model.mrope_state.release(request_id)


__all__ = [
    "EngramHistorySlots",
    "Hy4FlashDecodeTarget",
    "Hy4FlashFp8Sm103UnifiedCore",
    "Hy4FlashPrefillTarget",
    "MRoPEBatchState",
    "ModelingV2Hy4FlashFp8Sm103Unified",
]
