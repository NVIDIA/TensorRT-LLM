# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16-query attention for global target layers; K/V alone use unit-scale E4M3 storage."""

from dataclasses import dataclass
from itertools import accumulate
from typing import NamedTuple
from weakref import WeakKeyDictionary

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheManagerV2,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.quantization import QuantMode

from ..kernels.paged_verify import PagedVerifyPlan
from ..ops.attention.ergo_paged_kv import ergo_append_kv, ergo_stage_kv
from ..ops.attention.ergo_paged_prefill import ergo_paged_prefill
from ..ops.attention.ergo_paged_verify import ergo_paged_verify
from ..ops.attention.ergo_ragged_prefill import RaggedOffsets, RaggedWorkspace, ergo_ragged_prefill
from ..ops.attention.ergo_split_context import (
    ContextWorkspace,
    SplitContextBatch,
    ergo_split_context,
)
from .context_plan import Limits, plan_context


class _CopySite(device_copy.CopySiteEnum):
    CONTEXT_PLAN = ("ergo.global_context_plan", device_copy.Direction.H2D)


class ContextCall(NamedTuple):
    rows: slice
    table: torch.Tensor
    lengths: torch.Tensor
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    max_q: int
    max_kv: int


class RaggedContext(NamedTuple):
    rows: slice
    keys: slice
    offsets: RaggedOffsets


class PageGroup(NamedTuple):
    requests: torch.Tensor
    pages: torch.Tensor
    first: torch.Tensor
    max_pages: int
    calls: tuple[ContextCall, ...]
    split: tuple[SplitContextBatch, ...]
    ragged: tuple[RaggedContext, ...]
    compact: tuple[torch.Tensor, torch.Tensor] | None


class Context(NamedTuple):
    cu_q: torch.Tensor
    q: torch.Tensor
    kv: torch.Tensor
    rows: int
    max_q: int
    groups: tuple[PageGroup, ...]


def _prepare_context(
    limits: Limits, q: list[int], kv: list[int], device: torch.device, ordinals: torch.Tensor
) -> Context:
    """Upload disjoint operands once per live batch, before any layer or graph break reads them."""
    plan = plan_context(limits, q, kv)
    words = plan.table_words
    counts = []

    def vector(values):
        nonlocal words
        t = slice(words, words + len(values))
        words = t.stop
        counts.append((t, values))
        return t

    inputs = [vector(x) for x in (tuple(accumulate(q, initial=0)), q, kv)]
    groups = []
    for stage in plan.stages:
        group = [vector(x) for x in (stage.requests, stage.pages, stage.first_pages)]
        calls = []
        for call in stage.calls:
            ps = call.pieces
            start = ps[0].step_row
            lens = [p.visible_keys for p in ps]
            cu = call.query_offsets
            calls.append(
                (
                    slice(start, start + cu[-1]),
                    vector(lens),
                    vector(cu),
                    vector(call.kv_offsets),
                    max(p.rows for p in ps),
                    max(lens),
                )
            )
        split = [
            (vector(b.tiles), vector(b.rows), b.splits, b.query_tile) for b in stage.split_calls
        ]
        ragged = []
        for c in stage.ragged_calls:
            p = c.pieces[0]
            offsets = RaggedOffsets(c.query_offsets, c.kv_offsets)
            k0 = p.first_page * 32
            ragged.append(
                RaggedContext(
                    slice(p.step_row, p.step_row + offsets.query[-1]),
                    slice(k0, k0 + offsets.kv[-1]),
                    offsets,
                )
            )
        spans = stage.compact_spans()
        compact = None if spans is None else (vector(spans[0]), vector(spans[1]))
        groups.append((group, max(stage.pages), calls, split, tuple(ragged), compact))
    host = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
    arr = host.numpy()
    for t, values in counts:
        arr[t] = values
    tables = plan.pack_tables(host[: plan.table_words], ordinals)
    gpu = torch.empty((words,), dtype=torch.int32, device=device)
    device_copy.copy(_CopySite.CONTEXT_PLAN, gpu, host)
    tab = (gpu[t.storage_offset() : t.storage_offset() + t.numel()].view(t.shape) for t in tables)
    stages = tuple(
        PageGroup(
            *(gpu[t] for t in group),
            maxp,
            tuple(
                ContextCall(rows, next(tab), gpu[lengths], gpu[cq], gpu[ck], mq, mk)
                for rows, lengths, cq, ck, mq, mk in calls
            ),
            tuple(SplitContextBatch(gpu[t].view(-1, 6), gpu[r], ns, nq) for t, r, ns, nq in split),
            ragged,
            None if compact is None else (gpu[compact[0]], gpu[compact[1]]),
        )
        for group, maxp, calls, split, ragged, compact in groups
    )
    return Context(*(gpu[t] for t in inputs), sum(q), max(q), stages)


class _Pool(NamedTuple):
    pages: torch.Tensor
    table_index: int


@dataclass(frozen=True)
class PageStep:
    # The native pool view does not own its storage. Keep its exact manager alive for the step.
    manager: KVCacheManagerV2
    pools: dict[int, _Pool]
    tables: torch.Tensor
    lengths: torch.Tensor
    context: Context


class GlobalAttention:
    def __init__(self, config, layers, device, kv_heads: int):
        self.kv_heads = kv_heads
        self.query_heads = config.pretrained_config.num_attention_heads // (
            1 if config.mapping.enable_attention_dp else config.mapping.attn_tp_size
        )
        if (kv_heads, self.query_heads) not in ((1, 4), (1, 8), (2, 16), (8, 64)):
            raise ValueError("Unsupported rank-local query and KV head counts")
        self.layers = tuple(layers)
        max_seq = config.max_seq_len
        if not max_seq or not config.max_batch_size:
            raise ValueError("global FP8 KV requires resolved sequence and batch limits")
        pages = (max_seq + 31) // 32
        self.limits = Limits(
            self.query_heads,
            torch.cuda.get_device_properties(device).multi_processor_count,
            pages,
            max_seq,
            config.max_batch_size,
            config.max_num_tokens,
        )
        self.ordinals = torch.arange(pages, dtype=torch.int32, device="cpu")
        self.key = torch.zeros((pages, kv_heads, 32, 128), dtype=torch.bfloat16, device=device)
        self.value = torch.zeros_like(self.key)
        self.split_workspace = (
            ContextWorkspace.build(self.key, self.value, self.limits.split_capacity)
            if self.limits.split_capacity
            else None
        )
        self.ragged_workspace = (
            RaggedWorkspace(device, config.max_batch_size)
            if self.limits.split_capacity and max_seq >= 16384
            else None
        )
        self.workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=device)
        self.counter = torch.zeros(1 << 20, dtype=torch.uint8, device=device)
        single_tep16 = self.query_heads == 4 and config.max_batch_size == 1 and get_env_enable_pdl()
        self.verify_plans = {
            r: PagedVerifyPlan.build(
                device,
                r,
                kv_heads,
                self.query_heads // kv_heads,
                single_tep16=single_tep16 and r == 9,
            )
            for r in (1, 9)
        }
        empty = torch.zeros(1, dtype=torch.int32, device=device)
        self.decode_context = Context(empty, empty[:0], empty[:0], 0, 0, ())
        self._bindings: WeakKeyDictionary = WeakKeyDictionary()

    def bind(self, manager, tables):
        """Bind the native view for this manager, not a former sizing allocation or a captured table."""
        if not isinstance(manager, KVCacheManagerV2):
            raise TypeError("global FP8 KV needs a native unified V2 manager")
        if manager in self._bindings:
            return self._bindings[manager]
        specs = manager.layer_specs
        if not specs or not any(s.owner is KVCacheLayerOwner.DRAFT for s in specs):
            raise ValueError(
                "global FP8 KV requires separate BF16 draft layers in the unified cache"
            )
        compressed = {s.global_layer_id for s in specs if s.dtype == DataType.FP8}
        if compressed != set(self.layers) or any(
            s.dtype != DataType.BF16 for s in specs if s.global_layer_id not in compressed
        ):
            raise ValueError("only the declared global target layers may use FP8 KV")
        pools = {}
        for layer in self.layers:
            spec = manager.get_layer_cache_spec(layer)
            if not (
                spec.dtype == DataType.FP8
                and spec.owner is KVCacheLayerOwner.TARGET
                and spec.sliding_window_size is None
                and spec.num_kv_heads == self.kv_heads
                and spec.head_dim == 128
                and manager.tokens_per_block == 32
                and manager.get_layer_kv_factor(layer) == 2
            ):
                raise ValueError("unexpected global KV layer geometry")
            local = manager.layer_offsets[layer]
            i = int(manager.kv_cache_pool_mapping[local, 0])
            bound = manager.get_attention_page_extent(local)
            pool, _, _ = thop.build_trtllm_gen_kv_cache_metadata(
                manager.kv_cache_pool_pointers,
                manager.kv_cache_pool_mapping,
                tables,
                local,
                self.kv_heads,
                32,
                128,
                2,
                bound,
                int(QuantMode.FP8_KV_CACHE),
                0,
                1,
                torch.bfloat16,
            )
            pools[layer] = _Pool(pool, i)
        self._bindings[manager] = pools
        return pools

    def prepare(self, md):
        tables = md.kv_cache_block_offsets
        manager = md.kv_cache_manager
        pools = self.bind(manager, tables)
        ctx = self.decode_context
        if md.num_contexts:
            n = md.num_contexts
            q = md.seq_lens[:n].tolist()
            kv = md.kv_lens_runtime[:n].tolist()
            if sum(q) != md.num_ctx_tokens:
                raise ValueError("live context lengths do not cover the packed query rows")
            ctx = _prepare_context(self.limits, q, kv, self.key.device, self.ordinals)
        return PageStep(manager, pools, tables, md.kv_lens_cuda_runtime[: md.num_seqs], ctx)

    def attend(
        self,
        step: PageStep,
        qkv: torch.Tensor,
        out: torch.Tensor,
        layer: int,
        gen_rows: int,
        *,
        skip_append: bool = False,
    ) -> None:
        pages, index = step.pools[layer]
        lengths = step.lengths
        table = step.tables[index, : lengths.numel()]
        ctx = step.context
        n = ctx.q.numel()
        if n < lengths.numel() and gen_rows not in (1, 9):
            raise ValueError(
                "global FP8 KV generation needs a single token or an eight-token verification block"
            )
        if skip_append:
            if n or self.query_heads != 4 or lengths.numel() != 1 or gen_rows != 9:
                raise ValueError(
                    "Only the TP16 projection for one verify block can append global KV"
                )
        else:
            max_q = max(ctx.max_q, gen_rows if n < lengths.numel() else 0)
            ergo_append_kv(
                qkv,
                pages,
                table,
                lengths,
                ctx.cu_q,
                ctx.q,
                ctx.kv,
                context_rows=ctx.rows,
                gen_q=gen_rows,
                max_q=max_q,
            )
        q = qkv[:, : self.query_heads * 128].unflatten(1, (self.query_heads, 128))
        o = out.view(-1, self.query_heads, 128)
        for group in ctx.groups:
            ergo_stage_kv(
                pages,
                table,
                group.requests,
                group.pages,
                group.first,
                self.key,
                self.value,
                max_pages=group.max_pages,
                compact=group.compact,
            )
            if self.split_workspace is not None:
                for batch in group.split:
                    ergo_split_context(q[: ctx.rows], self.split_workspace, batch, o[: ctx.rows])
            if self.ragged_workspace is not None:
                for run in group.ragged:
                    ergo_ragged_prefill(
                        q[run.rows],
                        self.key.view(-1, 1, 128)[run.keys],
                        self.value.view(-1, 1, 128)[run.keys],
                        run.offsets,
                        self.ragged_workspace,
                        o[run.rows],
                    )
            for c in group.calls:
                ergo_paged_prefill(
                    q[c.rows],
                    self.key,
                    self.value,
                    c.table,
                    c.lengths,
                    c.cu_q,
                    c.cu_kv,
                    o[c.rows],
                    self.workspace,
                    self.counter,
                    max_q=c.max_q,
                    max_kv=c.max_kv,
                    enable_pdl=False,
                )
        if n < lengths.numel():
            ergo_paged_verify(
                q[ctx.rows :],
                pages,
                table[n:],
                lengths[n:],
                o[ctx.rows :],
                self.verify_plans[gen_rows],
            )
