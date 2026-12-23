# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare worker-local global attention against the serving manager's live pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from ...kernels.paged_verify_launch import HEAD_DIM, HEADS, MAX_UNITS, QUERY_ROWS, VerifyPlan
from .context_scratch import PreparedScratchGroup, ScratchContextReader, plan_groups
from .mixed_kv_append import MixedAppendPlan, mixed_kv_append
from .paged_context_read import ContextReadPlan, ContextRequest, paged_context_read
from .paged_generation_read import GenerationReadPlan, paged_generation_read
from .paged_global_verify import GlobalVerifyStep

if TYPE_CHECKING:
    from ...cache_layout import GlobalAttention, GlobalAttentionPaths, MixedAttentionMetadata

GenerationRead = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None]


def _use_paged_context(rows: int, kv: int, sms: int) -> bool:
    """SM103 cost policy: compare split attention work to repeated walks of BF16 scratch."""
    if not 0 < rows <= 8192 or kv < 8192:
        return False
    step = max(1, sms // 16) * 256
    walked = sum(kv - rows + min(i + step, rows) for i in range(0, rows, step))
    scratch_ns = 11.2 * walked + 0.3 * kv
    modeled_calls = ((rows // 16) * 16 + 2047) // 2048 + int(rows % 16 != 0)
    flops = 4.0 * 16 * 128 * rows * (kv - rows / 2)
    paged_ns = flops / (0.45 * 2.5e15) * 1e9 + 30000 * max(1, modeled_calls)
    return 1.2 * paged_ns < scratch_ns


@dataclass(frozen=True)
class MixedGlobalAttention:
    """Load-time read resources for one worker; request state belongs to the step."""

    context: ContextReadPlan | None
    scratch: ScratchContextReader
    sms: int
    bind_generation_read: Callable[[int, torch.Tensor], GenerationRead]
    kv_heads: int = 2
    max_batch: int = MAX_UNITS // 2

    @classmethod
    def prepare(
        cls,
        device: torch.device,
        *,
        scratch_pages: int,
        enable_pdl: bool,
        max_batch: int = MAX_UNITS // 2,
    ) -> MixedGlobalAttention:
        """Prepare both read paths before cache sizing."""
        context = ContextReadPlan.prepare(device)
        generation = GenerationReadPlan.prepare(context, enable_pdl=enable_pdl)
        return cls(
            context,
            ScratchContextReader.prepare(device, scratch_pages, enable_pdl=enable_pdl),
            torch.cuda.get_device_properties(device).multi_processor_count,
            generation.bind,
            max_batch=max_batch,
        )

    def bind(self, md: MixedAttentionMetadata, write_floors: tuple[int, ...]) -> GlobalAttention:
        nc = md.num_contexts
        ng = md.num_seqs - nc
        if (
            not 0 <= nc <= md.num_seqs
            or not 0 < md.num_seqs <= self.max_batch
            or md.effective_beam_width != 1
            or md.is_spec_dec_tree
        ):
            raise ValueError("Global attention needs a supported linear, single-beam batch")
        if len(write_floors) != nc or (self.kv_heads == 1 and any(write_floors)):
            raise ValueError("Unexpected context write floors for this worker")
        if nc and self.kv_heads == 2 and (md.request_ids is None or len(md.request_ids) < nc):
            raise ValueError("Cannot resolve per-request context write floors without request IDs")
        lengths = md.kv_lens_cuda_runtime
        gen_tokens = md.num_tokens - md.num_ctx_tokens
        width = gen_tokens // ng if ng else 1
        if (
            width not in (1, QUERY_ROWS)
            or gen_tokens != ng * width
            or ng * self.kv_heads > MAX_UNITS
        ):
            raise ValueError("No FP32-partial generation tactic for this step")
        dev = lengths.device
        if nc:
            ctx = md.prompt_lens_cpu_runtime
            kv = md.kv_lens_runtime
            if any(
                t.ndim != 1 or t.device.type != "cpu" or t.dtype != torch.int32 or t.numel() < nc
                for t in (ctx, kv)
            ):
                raise ValueError("Missing host context rows or logical KV lengths")
            queries = ctx[:nc].tolist()
            if sum(queries) != md.num_ctx_tokens:
                raise ValueError("Context request rows do not cover the step")
            append = MixedAppendPlan.prepare(
                queries,
                kv[:nc].tolist(),
                write_floors=write_floors,
                generations=ng,
                generation_width=width,
                device=dev,
            )
        else:
            if md.num_ctx_tokens or lengths.ndim != 1 or lengths.numel() < ng:
                raise ValueError("Missing generation rows or device lengths")
            append = MixedAppendPlan.generation_only(width, lengths[:ng])
        live = append.active_lengths(lengths)
        selected = frozenset(
            i
            for i, row in enumerate(append.contexts)
            if self.context is not None and _use_paged_context(row.count, row.kv_length, self.sms)
        )
        groups = plan_groups(
            append.contexts, selected, self.scratch.keys.size(0), self.sms, kv_heads=self.kv_heads
        )
        scratch = tuple(PreparedScratchGroup.prepare(group, dev) for group in groups)
        paged = tuple(
            (i, row.start, ContextRequest.prepare(row.count, row.kv_length, dev))
            for i, row in enumerate(append.contexts)
            if i in selected
        )
        gen = self.bind_generation_read(width, live[nc:]) if ng else None
        heads = HEADS * self.kv_heads

        def attend(
            qkv: torch.Tensor,
            out: torch.Tensor,
            pages: torch.Tensor,
            table: torch.Tensor,
            metadata: MixedAttentionMetadata,
            rows_per_generation: int,
        ) -> torch.Tensor:
            if (
                metadata is not md
                or rows_per_generation != width
                or qkv.shape != (md.num_tokens, (heads + 2 * self.kv_heads) * HEAD_DIM)
                or out.shape != (md.num_tokens, heads * HEAD_DIM)
                or out.dtype != torch.bfloat16
                or out.device != dev
                or not out.is_contiguous()
                or out.data_ptr() % 16
            ):
                raise ValueError("Context layer operands do not match the prepared step")
            if (gen is not None or paged) and (
                qkv.stride(0) % 8 or qkv.data_ptr() % 16 or pages.data_ptr() % 128
            ):
                raise ValueError("Unaligned paged attention views")
            if out.untyped_storage().data_ptr() in (
                t.untyped_storage().data_ptr() for t in (qkv, pages, table, live)
            ):
                raise ValueError("Attention output must not share its inputs' storage")
            q = qkv[:, : heads * HEAD_DIM].unflatten(1, (heads, HEAD_DIM))
            dst = out.unflatten(1, (heads, HEAD_DIM))
            mixed_kv_append(append, qkv, pages, table, live)
            for i, start, req in paged:
                sl = slice(start, start + req.rows)
                paged_context_read(self.context, req, q[sl], dst[sl], pages, table[i])
            for group in scratch:
                self.scratch.read(group, q, dst, pages, table)
            if gen is not None:
                gen(
                    q[append.context_tokens :],
                    dst[append.context_tokens :],
                    pages,
                    table[nc : nc + ng],
                )
            return out

        return attend


def prepare_worker_paths(
    device: torch.device, *, kv_heads: int, scratch_pages: int, max_batch: int, enable_pdl: bool
) -> GlobalAttentionPaths:
    """Bind both warmup and serving phases before sizing a TP4 or TP8 worker's cache."""
    from ...cache_layout import GlobalAttentionPaths

    if kv_heads not in (1, 2) or not 0 < max_batch * kv_heads <= MAX_UNITS:
        raise ValueError("Unsupported paged global attention worker geometry")
    if kv_heads == 2:
        mixed = MixedGlobalAttention.prepare(
            device, scratch_pages=scratch_pages, max_batch=max_batch, enable_pdl=enable_pdl
        )
        return GlobalAttentionPaths(mixed.bind, mixed.bind)

    verify = VerifyPlan.prepare(device, max_batch, enable_pdl=enable_pdl)
    generation = GlobalVerifyStep(verify)

    def bind_suffix(width: int, lengths: torch.Tensor) -> GenerationRead:
        def read(
            q: torch.Tensor, out: torch.Tensor, pages: torch.Tensor, table: torch.Tensor
        ) -> None:
            # The mixed append already wrote the generation suffix.
            paged_generation_read(verify, width, q, out, pages, table, lengths)

        return read

    mixed = MixedGlobalAttention(
        None,
        ScratchContextReader.prepare(device, scratch_pages, kv_heads=1, enable_pdl=enable_pdl),
        torch.cuda.get_device_properties(device).multi_processor_count,
        bind_suffix,
        kv_heads=1,
        max_batch=max_batch,
    )
    return GlobalAttentionPaths(mixed.bind, lambda _md, _floors: generation)
