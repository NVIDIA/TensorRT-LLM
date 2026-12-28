# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill context scorer: the Q8KV8 prefill scorer in place of the OnlyScore proxy pass.

On pure-prefill steps each sparse layer scores its rows against the gathered E4M3 copy of the NVFP4 index-K pages.
The scorer uses the same FP8 UMMA accumulation order as the proxy, so page maxima and top-16 tables match it bit for
bit. Its plan is built once per step on the first sparse layer.

* Top-k path (:func:`select_topk`): long steps whose longest row has enough pages. Per-task top-16 lists are merged
  into a [tokens, KV heads, 16] table; maxima are never stored.
* Head-major path (:func:`head_major_scores`): other steps. Maxima are written as [heads, pages, tokens] for the
  indexer's select.

The scorer writes only pages before each query's own; the select masks the rest and forces the local page, so
unwritten cells are never read. Steps past `MAX_PAGES` or layers with unsupported inputs return None and fall back
to the proxy pass.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_indexer as _fam_indexer
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from . import scorer_kernels as _kernels

__all__ = ["MAX_PAGES", "accepts", "check_config", "head_major_scores", "prewarm", "select_topk"]

PAGE = 128
HEAD_DIM = 128
# Max block-table width the scorer accepts.
MAX_PAGES = 8192
_SUPPORTED_NUM_HEADS = (1, 2, 4)
_TMA_ALIGNMENT = 16


@dataclasses.dataclass
class _StepPlan:
    """One step's scorer plan over its rows [0, batch)."""

    key: object  # The step's host query-length tensor, new every step.
    total_q: int
    num_heads: int
    max_pages: int
    pages_total: int
    # Device (cu_seqlens_q, seq_lens, block table, max_seqlen_q).
    build: tuple
    plan: object = None
    topk: object = None
    topk_chunk: int = 0
    topk_chunks: int = 0


# Current step's plan; a step outside the scorer's shapes keeps its key with no plan.
_STEP: dict = {"key": None, "plan": None}
_KERNELS: dict = {}
_LOGGED: set = set()


def _interface():
    """Return the Q8KV8 indexer interface module."""
    _kernels.install_packaged_shim()
    from fmha_sm100_q8kv8 import q8_indexer_interface

    return q8_indexer_interface


def check_config(config) -> None:
    """Raise unless the config has one index head per KV head, top-16, init_blocks 0 and local_blocks 1."""
    problems = []
    if int(config.num_index_heads) not in _SUPPORTED_NUM_HEADS:
        problems.append(
            f"{config.num_index_heads} index heads (the scorer takes {_SUPPORTED_NUM_HEADS})"
        )
    if int(config.num_index_heads) != int(config.num_kv_heads):
        problems.append("index heads grouped over KV heads")
    if int(config.topk) != _kernels.TOPK:
        problems.append(f"top-k {config.topk}")
    if int(config.init_blocks) != 0 or int(config.local_blocks) != 1:
        problems.append(f"init_blocks {config.init_blocks} / local_blocks {config.local_blocks}")
    if problems:
        raise ValueError(
            "MiniMax-M3.1 sm_103 DEP4 context MSA: the prefill scorer does not serve this indexer: "
            + "; ".join(problems)
        )


def host_inputs(qo: np.ndarray, kv: np.ndarray) -> Optional[tuple]:
    """Return (int32 [cu_seqlens_q | seq_lens | page table], total_q, max_pages, total pages), or None.

    The page table addresses the gathered index-K copy, where each row's pages follow the previous rows'. Columns past
    a row's pages read page 0 and are never scored.
    """
    batch = int(qo.shape[0])
    if batch == 0 or kv.shape != qo.shape or (qo <= 0).any() or (kv < qo).any():
        return None
    pages = (kv + PAGE - 1) // PAGE
    max_pages = int(pages.max())
    if max_pages > MAX_PAGES:
        return None
    starts = np.cumsum(pages) - pages
    cols = np.arange(max_pages, dtype=np.int64)
    table = np.where(cols[None, :] < pages[:, None], starts[:, None] + cols[None, :], 0)
    cu_q = np.zeros(batch + 1, dtype=np.int64)
    np.cumsum(qo, out=cu_q[1:])
    host = np.concatenate([cu_q, kv, table.reshape(-1)]).astype(np.int32)
    return host, int(qo.sum()), max_pages, int(pages.sum())


def accepts(
    qo_lens_cpu: torch.Tensor, kv_lens_cpu: torch.Tensor, qo_offset_cpu: Optional[torch.Tensor]
) -> bool:
    """Whether a pure-prefill step with these host lengths is inside the scorer's shapes."""
    return (
        host_inputs(qo_lens_cpu.numpy().astype(np.int64), kv_lens_cpu.numpy().astype(np.int64))
        is not None
    )


def _topk_wanted(total_q: int, max_pages: int) -> bool:
    """Whether a step with these rows and pages takes the top-k path."""
    return total_q >= max(_fam_indexer.PREFILL_SELECT_TILE_MIN_ROWS, 1) and (
        max(_fam_indexer.PREFILL_SELECT_TILE_MIN_BLOCKS, 1) <= max_pages <= MAX_PAGES
    )


def _plan_state(
    cu_q, seq_lens, block_table, *, total_q, max_seqlen_q, max_pages, num_heads, topk_chunk=0
):
    """Build the Q8KV8 wrapper's device task plan without its score buffers.

    With topk_chunk > 0, each Q tile's pages are cut into chunks of that many pages for the top-k path.
    """
    qi = _interface()
    build = qi.Q8KV8PrefillIndexerPlanBuild
    device = block_table.device
    batch = int(cu_q.numel()) - 1
    total_rows = total_q * num_heads
    q_tile_capacity = -(-total_rows // build.q_tile) + batch - 1
    # A top-k plan has at most ceil(max_pages / topk_chunk) tasks per Q tile.
    capacity_chunk = topk_chunk if topk_chunk > 0 else qi._PREFILL_TASK_CAPACITY_PAGE_CHUNK
    task_capacity = q_tile_capacity * -(-max_pages // capacity_chunk)
    state = qi._PrefillPlanState(
        cu_seqlens_q=cu_q,
        seq_lens=seq_lens,
        block_table=block_table,
        task_descriptors=torch.empty(
            (build.num_buckets, task_capacity, build.descriptor_words),
            dtype=torch.int32,
            device=device,
        ),
        task_counts=torch.empty((build.num_buckets,), dtype=torch.int32, device=device),
        plan_error=torch.empty((1,), dtype=torch.int32, device=device),
        task_capacity=task_capacity,
        num_candidate_q_tiles=batch * -(-max_seqlen_q * num_heads // build.q_tile),
        max_page_chunk=topk_chunk if topk_chunk > 0 else build.large_page_chunk,
        total_q=total_q,
        num_heads=num_heads,
        scores=None,
        num_valid_pages=torch.empty((total_rows,), dtype=torch.int32, device=device),
        topk_indices=None,
    )
    if topk_chunk > 0:
        _run_topk_plan(state)
    else:
        qi._run_prefill_plan(state)
    return state


def _run_topk_plan(state) -> None:
    """Run the packaged prefill plan builder with the top-k chunking."""
    import cutlass.cute as cute
    from cutlass import Int32

    qi = _interface()
    capability = qi._require_supported_device(state.block_table.device)
    build_cls = _kernels.topk_plan_build_class()
    plan_static = (build_cls.num_buckets, build_cls.q_tile, build_cls.descriptor_words)
    reset_compiled = qi._compile_or_load(
        qi._cute_kernel_key("q8kv8_indexer_prefill_plan_reset_sm100", capability, *plan_static),
        lambda: cute.compile(
            qi.Q8KV8PrefillIndexerPlanReset(),
            *qi._cute_arguments((), (state.task_counts, state.plan_error)),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        ),
    )
    build_args = (
        state.cu_seqlens_q,
        state.seq_lens,
        state.num_valid_pages,
        state.task_descriptors,
        state.task_counts,
        state.plan_error,
    )
    build_compiled = qi._compile_or_load(
        qi._cute_kernel_key(
            "msa_ctx_q8kv8_prefill_plan_build_topk_sm100",
            capability,
            *plan_static,
            ("page_chunk", build_cls.split_page_chunk, build_cls.large_page_chunk),
        ),
        lambda: cute.compile(
            build_cls(),
            *qi._cute_arguments((), build_args),
            Int32(state.num_candidate_q_tiles),
            Int32(state.task_capacity),
            Int32(state.num_heads),
            Int32(state.max_page_chunk),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        ),
    )
    reset_compiled(state.task_counts, state.plan_error)
    build_compiled(
        *build_args,
        state.num_candidate_q_tiles,
        state.task_capacity,
        state.num_heads,
        state.max_page_chunk,
    )


def _new_plan(
    qo_lens_cpu, kv_lens_cpu, num_heads: int, device: torch.device
) -> Optional[_StepPlan]:
    """Return the scorer's plan for a pure-prefill step, or None outside its shapes."""
    qo = qo_lens_cpu.numpy().astype(np.int64)
    kv = kv_lens_cpu.numpy().astype(np.int64)
    inputs = host_inputs(qo, kv)
    if inputs is None:
        return None
    host, total_q, max_pages, pages_total = inputs
    batch = int(qo.shape[0])
    staged = maybe_pin_memory(torch.from_numpy(host)).to(device, non_blocking=True)
    build = (
        staged[: batch + 1],
        staged[batch + 1 : 2 * batch + 1],
        staged[2 * batch + 1 :].view(batch, max_pages),
        int(qo.max()),
    )
    plan = _StepPlan(qo_lens_cpu, total_q, num_heads, max_pages, pages_total, build)
    cu_q, seq_lens, table, max_seqlen_q = build
    if _topk_wanted(total_q, max_pages):
        # One persistent 2-CTA cluster per two SMs.
        plan.topk_chunks = _kernels.choose_chunks(
            qo, kv, num_heads, _interface()._sm_count(device) // 2
        )
        plan.topk_chunk = _kernels.chunk_pages(max_pages, plan.topk_chunks)
        plan.topk = _plan_state(
            cu_q,
            seq_lens,
            table,
            total_q=total_q,
            max_seqlen_q=max_seqlen_q,
            max_pages=max_pages,
            num_heads=num_heads,
            topk_chunk=plan.topk_chunk,
        )
    else:
        plan.plan = _plan_state(
            cu_q,
            seq_lens,
            table,
            total_q=total_q,
            max_seqlen_q=max_seqlen_q,
            max_pages=max_pages,
            num_heads=num_heads,
        )
    return plan


def _step_plan(
    qo_lens_cpu, kv_lens_cpu, num_heads: int, device: torch.device
) -> Optional[_StepPlan]:
    """Return this step's plan, building it on the step's first sparse layer."""
    if _STEP["key"] is not qo_lens_cpu:
        _STEP["key"] = qo_lens_cpu
        _STEP["plan"] = _new_plan(qo_lens_cpu, kv_lens_cpu, num_heads, device)
    return _STEP["plan"]


def _inputs_take(idx_q: torch.Tensor, idx_k_paged: torch.Tensor) -> bool:
    """Whether the layer's inputs suit the scorer: eager, E4M3 index-Q and aligned E4M3 index-K pages."""
    return not (
        torch.cuda.is_current_stream_capturing()
        or idx_q.dtype != torch.float8_e4m3fn
        or idx_k_paged.dtype != torch.float8_e4m3fn
        or idx_q.dim() != 3
        or int(idx_q.shape[-1]) != HEAD_DIM
        or idx_k_paged.dim() != 4
        or tuple(idx_k_paged.shape[1:]) != (1, PAGE, HEAD_DIM)
        or not idx_k_paged.is_contiguous()
        or idx_k_paged.data_ptr() % _TMA_ALIGNMENT
    )


def _plan_takes(plan: _StepPlan, idx_q: torch.Tensor, idx_k_paged: torch.Tensor) -> bool:
    """Whether the inputs match the plan's token, head and page counts."""
    return (
        tuple(idx_q.shape) == (plan.total_q, plan.num_heads, HEAD_DIM)
        and int(idx_k_paged.shape[0]) == plan.pages_total
    )


def _aligned_q(idx_q: torch.Tensor) -> torch.Tensor:
    if idx_q.is_contiguous() and idx_q.data_ptr() % _TMA_ALIGNMENT == 0:
        return idx_q
    return idx_q.clone(memory_format=torch.contiguous_format)


def _compiled(kind: str, cls, q_rows, k_pages, metadata: tuple, extra: tuple):
    """Return the `kind` scorer kernel for this device, compiling it on first use."""
    device = q_rows.device
    key = (kind, device.index)
    kernel = _KERNELS.get(key)
    if kernel is None:
        import cutlass.cute as cute
        from cutlass import Int32

        qi = _interface()
        capability = torch.cuda.get_device_capability(device)
        ctas_per_sm, _, _ = cls.launch_config(capability)
        clusters = qi._sm_count(device) * ctas_per_sm // cls.cta_group_size
        kernel = cute.compile(
            cls(compute_capability=capability, num_persistent_clusters=clusters),
            *qi._cute_arguments((q_rows, k_pages), metadata),
            *(Int32(x) for x in extra),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _KERNELS[key] = kernel
    return kernel


def _head_major(plan: _StepPlan, q: torch.Tensor, idx_k_paged: torch.Tensor) -> torch.Tensor:
    """Return the page maxima as FP32 [heads, pages, tokens]."""
    tokens, heads = plan.total_q, plan.num_heads
    state = plan.plan
    scores = torch.empty((heads, plan.max_pages, tokens), dtype=torch.float32, device=q.device)
    q_rows = q.view(tokens * heads, 1, HEAD_DIM)
    k_pages = idx_k_paged.view(int(idx_k_paged.shape[0]), PAGE, HEAD_DIM)
    metadata = (state.block_table, scores, state.task_descriptors, state.task_counts)
    _compiled("head_major", _kernels.head_major_class(), q_rows, k_pages, metadata, (heads,))(
        q_rows, k_pages, *metadata, heads
    )
    return scores


def _topk(
    plan: _StepPlan, q: torch.Tensor, idx_k_paged: torch.Tensor, n_valid_blocks
) -> torch.Tensor:
    """Score into per-task top-k lists, then merge them into a [tokens, heads, 16] table."""
    tokens, heads = plan.total_q, plan.num_heads
    state = plan.topk
    q_rows = q.view(tokens * heads, 1, HEAD_DIM)
    k_pages = idx_k_paged.view(int(idx_k_paged.shape[0]), PAGE, HEAD_DIM)
    lists = _kernels.GROUPS * plan.topk_chunks
    partial = torch.empty(
        (tokens * heads, lists * _kernels.LIST_WORDS), dtype=torch.int32, device=q.device
    )
    metadata = (state.block_table, partial, state.task_descriptors, state.task_counts)
    _compiled("topk", _kernels.topk_class(), q_rows, k_pages, metadata, (heads, plan.topk_chunk))(
        q_rows, k_pages, *metadata, heads, plan.topk_chunk
    )
    nvb = n_valid_blocks.to(device=q.device, dtype=torch.int32).contiguous()
    out = torch.empty((heads, tokens, _kernels.TOPK), dtype=torch.int32, device=q.device).permute(
        1, 0, 2
    )
    _kernels.merge(partial, nvb, out, heads=heads, chunk=plan.topk_chunk)
    return out


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"MiniMax-M3.1 prefill scorer: {message}")


def select_topk(
    idx_q: torch.Tensor,
    idx_k_paged: torch.Tensor,
    qo_lens_cpu: Optional[torch.Tensor],
    kv_lens_cpu: Optional[torch.Tensor],
    n_valid_blocks: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Return the [tokens, KV heads, 16] top-k table, or None when the step takes another path."""
    if (
        qo_lens_cpu is None
        or kv_lens_cpu is None
        or n_valid_blocks is None
        or not _inputs_take(idx_q, idx_k_paged)
    ):
        return None
    plan = _step_plan(qo_lens_cpu, kv_lens_cpu, int(idx_q.shape[1]), idx_q.device)
    if plan is None or plan.topk is None or not _plan_takes(plan, idx_q, idx_k_paged):
        return None
    table = _topk(plan, _aligned_q(idx_q), idx_k_paged, n_valid_blocks[: plan.total_q])
    _log_once("topk", f"top-k path taken (first: {plan.total_q} tokens, {plan.max_pages} pages)")
    return table


def head_major_scores(
    idx_q: torch.Tensor,
    idx_k_paged: torch.Tensor,
    qo_lens_cpu: torch.Tensor,
    kv_lens_cpu: torch.Tensor,
    qo_offset_cpu: Optional[torch.Tensor],
    kv_indices: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Indexer `prefill_scorer_hook`: page maxima as [heads, pages, tokens], or None to use the proxy pass."""
    if not _inputs_take(idx_q, idx_k_paged):
        return None
    plan = _step_plan(qo_lens_cpu, kv_lens_cpu, int(idx_q.shape[1]), idx_q.device)
    if plan is None or plan.plan is None or not _plan_takes(plan, idx_q, idx_k_paged):
        return None
    scores = _head_major(plan, _aligned_q(idx_q), idx_k_paged)
    _log_once(
        "head_major",
        f"head-major path taken (first: {plan.total_q} tokens, {plan.max_pages} pages)",
    )
    return scores


def prewarm(num_index_heads: int) -> None:
    """Compile every scorer kernel with a one-row step so the first long context step does not."""
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, kv_len, heads = 256, 384, int(num_index_heads)
    qo = np.array([tokens], dtype=np.int64)
    kv = np.array([kv_len], dtype=np.int64)
    host, total_q, max_pages, pages_total = host_inputs(qo, kv)
    staged = torch.from_numpy(host).to(device)
    cu_q, seq_lens, table = staged[:2], staged[2:3], staged[3:].view(1, max_pages)
    plan = _StepPlan(None, total_q, heads, max_pages, pages_total, (cu_q, seq_lens, table, tokens))
    plan.plan = _plan_state(
        cu_q,
        seq_lens,
        table,
        total_q=tokens,
        max_seqlen_q=tokens,
        max_pages=max_pages,
        num_heads=heads,
    )
    q = torch.zeros((tokens, heads, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
    k = torch.zeros((pages_total, 1, PAGE, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
    _head_major(plan, q, k)
    nvb = torch.full((tokens,), pages_total, dtype=torch.int32, device=device)
    for chunks in _kernels.CHUNK_CHOICES:  # The merge compiles per chunk count.
        plan.topk_chunks = chunks
        plan.topk_chunk = _kernels.chunk_pages(max_pages, chunks)
        plan.topk = _plan_state(
            cu_q,
            seq_lens,
            table,
            total_q=tokens,
            max_seqlen_q=tokens,
            max_pages=max_pages,
            num_heads=heads,
            topk_chunk=plan.topk_chunk,
        )
        _topk(plan, q, k, nvb)
    torch.cuda.synchronize(device)
    logger.info(f"MiniMax-M3.1 prefill scorer: kernels built ({heads} index heads)")
