# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 SM103 TEP vocab-sharded ancestral vanilla-Markov sampling for DSpark."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_allgather as _ag
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allgather_module import (
    allgather_module,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import mnnvl_group
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.vocab_parallel_sample import (
    philox4x32,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative.vocab_parallel import markov_sampled_chain as _stock_chain
from tensorrt_llm.mapping import Mapping

from ...kernels.spec.tp_markov_sampled_chain import tp_markov_sampled_chain, tp_markov_splits
from ..comm.lamport_allgather import MAX_BYTES as LAMPORT_ALLGATHER_MAX_BYTES
from ..comm.lamport_allgather import RAISED_MAX_BYTES as LAMPORT_ALLGATHER_RAISED_MAX_BYTES
from ..comm.lamport_allgather import lamport_allgather, lamport_allgather_serves
from ..comm.lamport_vocab_gather import row_chunks
from ..comm.oproj_allreduce_push import lamport_workspace

if IS_CUTLASS_DSL_AVAILABLE:
    from ...kernels.spec import k31_markov_cluster_push as _mcp
    from ...kernels.spec import lamport_markov_reduce as _lam_mr

#: Kimi K3.1 vocabulary size and DSpark Markov rank.
VOCAB = 163840
MARKOV_RANK = 512

#: Maximum MNNVL Lamport multicast rounds for gathering FP32 probability shards (4 x 8 MiB = 32 MiB)
#: before handing larger batches (e.g. C44 = 202 MiB, C104 = 477 MiB) to NCCL all-gather.
_MAX_LAMPORT_PROBS_ROUNDS = 4


def gumbel_fine_torch(ra: torch.Tensor, rb: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch mirror of ``vocab_parallel._gumbel_fine`` on int64 uint32-valued tensors."""
    frac = ((rb >> 9).to(torch.float32) + 0.5) * (1.0 / 8388608.0)
    w = ((ra >> 9).to(torch.float32) + frac) * (1.0 / 8388608.0)
    w = torch.clamp(w, max=0.99999994)
    series = w * (1.0 + w * (0.5 + w * (1.0 / 3.0 + w * (0.25 + w * (0.2 + w * (1.0 / 6.0))))))
    e = torch.where(w < 0.0625, series, -torch.log(1.0 - w))
    return -torch.log(e)


def markov_sampled_chain_torch_reference(
    block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    probs_out: Optional[torch.Tensor],
    slots: Optional[torch.Tensor] = None,
    *,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
) -> torch.Tensor:
    """Pure-PyTorch (CPU or CUDA) reference for ``markov_sampled_chain`` with exact Philox noise."""
    num_reqs, num_steps, vocab = block_logits.shape
    device = block_logits.device
    tokens = torch.empty((num_reqs, num_steps), dtype=torch.int32, device=device)
    if num_reqs == 0 or num_steps == 0:
        return tokens
    temps = temperatures[:num_reqs].to(torch.float32)
    greedy = temps <= greedy_threshold
    inv_t = 1.0 / torch.where(greedy, torch.ones_like(temps), temps)
    seed_col = seeds[:num_reqs].to(torch.int64).view(num_reqs, 1)
    groups = torch.arange((vocab + 1) // 2, dtype=torch.int64, device=device).view(1, -1)
    zeros = torch.zeros((num_reqs, 1), dtype=torch.int64, device=device)

    prev = first_prev_tokens[:num_reqs].to(torch.int64)
    valid = (prev >= 0) & (prev < vocab)
    emb = torch.where(
        valid.unsqueeze(-1),
        markov_w1[torch.where(valid, prev, torch.zeros_like(prev))],
        torch.zeros((num_reqs, markov_w1.shape[1]), dtype=markov_w1.dtype, device=device),
    )

    for step in range(num_steps):
        bias = F.linear(emb, markov_w2)
        x = block_logits[:, step].to(torch.float32) + bias.to(torch.float32)
        s = x * inv_t.unsqueeze(-1)
        off_col = offsets[step, :num_reqs].to(torch.int64).view(num_reqs, 1)
        r0, r1, r2, r3 = philox4x32(
            seed_col, groups, off_col & 0xFFFFFFFF, (off_col >> 32) & 0xFFFFFFFF, zeros
        )
        noise = torch.stack((gumbel_fine_torch(r0, r1), gumbel_fine_torch(r2, r3)), dim=-1)
        noise = noise.reshape(num_reqs, -1)[:, :vocab]

        row_max = s.max(dim=-1, keepdim=True).values
        scores = torch.where(greedy.unsqueeze(-1), x, (s - row_max) + noise)
        step_tok = scores.argmax(dim=-1).to(torch.int32)
        tokens[:, step] = step_tok

        if probs_out is not None:
            shifted = s - row_max
            exp_s = torch.exp(shifted)
            softmax_probs = exp_s / exp_s.sum(dim=-1, keepdim=True)
            onehot = F.one_hot(step_tok.to(torch.int64), num_classes=vocab).to(torch.float32)
            step_probs = torch.where(greedy.unsqueeze(-1), onehot, softmax_probs)
            if slots is not None:
                probs_out[slots[:num_reqs].to(torch.int64), step, :vocab] = step_probs
            else:
                probs_out[:num_reqs, step, :vocab] = step_probs

        if step + 1 < num_steps:
            emb = markov_w1[step_tok.to(torch.int64)]
    return tokens


def gather_vocab_fp32(
    local: torch.Tensor,
    mapping: Mapping,
    all_reduce: Optional[AllReduce],
) -> torch.Tensor:
    """Gather ``[rows, shard]`` FP32 probability shards along dim -1 into ``[rows, world * shard]``.

    Uses one MNNVL Lamport multicast call up to ``RAISED_MAX_BYTES`` (8 MiB, e.g. B=1 K=7 at
    V=163840 is 4.59 MiB), chunked MNNVL Lamport calls up to ``_MAX_LAMPORT_PROBS_ROUNDS`` rounds
    (32 MiB), and the engine NCCL all-gather for larger batches or when MNNVL does not serve.
    """
    rows, shard = local.shape
    world = mapping.tp_size
    if world == 1:
        return local
    if lamport_allgather_serves(local, mapping, all_reduce, LAMPORT_ALLGATHER_RAISED_MAX_BYTES):
        return lamport_allgather(local, mapping, all_reduce, LAMPORT_ALLGATHER_RAISED_MAX_BYTES)
    per_call = LAMPORT_ALLGATHER_RAISED_MAX_BYTES // (world * shard * 4)
    if (
        per_call >= 1
        and rows <= _MAX_LAMPORT_PROBS_ROUNDS * per_call
        and lamport_allgather_serves(
            local[:1], mapping, all_reduce, LAMPORT_ALLGATHER_RAISED_MAX_BYTES
        )
    ):
        out = torch.empty((rows, world * shard), dtype=torch.float32, device=local.device)
        use_pdl = get_env_enable_pdl()
        for begin, end in row_chunks(rows, per_call):
            ws = lamport_workspace(all_reduce, end - begin, 2 * shard, one_shot=True)
            _ag.run_lamport_allgather(ws, local[begin:end], out[begin:end], use_pdl)
        return out
    return allgather_module(local, mapping, -1, None)


def _can_use_cluster_push_markov(
    local_block_logits: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2_shard: torch.Tensor,
    stage_probs: Optional[torch.Tensor],
    mapping: Optional[Mapping],
    all_reduce: Optional[AllReduce],
) -> bool:
    """Whether the Cluster-8 tcgen05 epilogue-push Markov pipeline serves this call."""
    if not IS_CUTLASS_DSL_AVAILABLE or mapping is None or all_reduce is None:
        return False
    group = mnnvl_group(all_reduce)
    if group is None:
        return False
    world = group[0].tp_size
    if world != mapping.tp_size or world <= 1:
        return False
    num_reqs, _, shard_width = local_block_logits.shape
    if not _mcp.can_use_cluster_push(
        local_block_logits, markov_w1, markov_w2_shard, world, stage_probs
    ):
        return False
    total_slots = world * (shard_width // 1024)
    return num_reqs * total_slots * 16 <= LAMPORT_ALLGATHER_MAX_BYTES


def try_greedy_markov_chain(
    logits: torch.Tensor,
    anchor: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    mapping: Mapping,
    all_reduce: Optional[AllReduce],
) -> Optional[torch.Tensor]:
    """Greedy DSpark proposals over the TP vocabulary shards, with one multicast per position."""
    batch, steps, width = logits.shape
    if (
        mapping.tp_size not in (8, 16)
        or not 1 <= batch <= 16
        or steps not in (5, 7)
        or w1.shape[0] != width * mapping.tp_size
        or w2.shape != w1.shape
        or anchor.device != logits.device
        or anchor.dtype not in (torch.int32, torch.int64)
        or anchor.numel() != batch
        or not anchor.is_contiguous()
    ):
        return None
    w2_shard = w2.narrow(0, mapping.tp_rank * width, width)
    if not _can_use_cluster_push_markov(logits, w1, w2_shard, None, mapping, all_reduce):
        return None
    workspace = lamport_workspace(all_reduce, batch, 8 * (width // 1024), one_shot=True)
    tokens = torch.empty((batch, steps), device=logits.device, dtype=torch.int32)
    norms = torch.empty((batch, 2 * steps), device=logits.device, dtype=torch.float32)
    return _mcp.run_markov_cluster_push_chain(
        logits,
        anchor,
        w1,
        w2_shard,
        None,
        None,
        None,
        None,
        None,
        tokens,
        norms,
        ws=workspace,
        tp_size=mapping.tp_size,
        tp_rank=mapping.tp_rank,
        use_pdl=get_env_enable_pdl(),
    )


def _can_use_lamport_markov_reduce(
    num_reqs: int,
    splits: int,
    markov_w1: torch.Tensor,
    mapping: Optional[Mapping],
    all_reduce: Optional[AllReduce],
) -> bool:
    """Whether the fused CuTe DSL Lamport all-gather + Markov reduce kernel serves this step."""
    if not IS_CUTLASS_DSL_AVAILABLE or mapping is None or all_reduce is None or num_reqs <= 0:
        return False
    group = mnnvl_group(all_reduce)
    if group is None:
        return False
    world = group[0].tp_size
    total_splits = world * splits
    row_bytes_emb = markov_w1.shape[1] * markov_w1.element_size()
    return (
        world > 1
        and world == mapping.tp_size
        and markov_w1.is_cuda
        and markov_w1.is_contiguous()
        and row_bytes_emb > 0
        and row_bytes_emb % 16 == 0
        and markov_w1.data_ptr() % 16 == 0
        and 1 <= total_splits <= _lam_mr.MAX_TOTAL_SLOTS
        and num_reqs * total_splits * 16 <= LAMPORT_ALLGATHER_MAX_BYTES
        and torch.cuda.get_device_capability(markov_w1.device) in ((10, 0), (10, 3))
    )


def _cell_spec(tp_size: int, batch: int, steps: int = 7, **overrides) -> dict:
    spec = dict(
        tp_size=tp_size,
        batch=batch,
        steps=steps,
        vocab=VOCAB,
        rank=MARKOV_RANK,
        logits_dtype=torch.bfloat16,
        temperature=1.0,
        greedy_rows=0,
        use_slots=True,
        store_probs=True,
        invalid_anchor=False,
    )
    spec.update(overrides)
    return spec


class K31TpMarkovSampledChain(OpWrapper):
    """TP-sharded ancestral temperature-only DSpark vanilla-Markov block chain.

    Eliminates both the pre-chain full-vocab logits gather and the K-step full-vocab
    ``markov_w2`` GEMV (168 MiB x K -> 10.5 MiB x K on TP16, 21 MiB x K on TP8). Each rank runs
    the Markov bias GEMV and 64-bit Philox Gumbel-max over its own vocab shard, all-gathers only
    the tiny ``[B, 4 * splits]`` FP32 reduction summary per step, and (when ``probs_out`` is not
    None) normalizes its shard and gathers the FP32 probabilities once at the end.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP1 single-rank equivalence against stock markov_sampled_chain (B=4, K=7)",
            spec=_cell_spec(1, 4),
        ),
        Cell(
            why="C1 TEP16 low-latency decode (B=1, K=7, V=163840, shard=10240)",
            spec=_cell_spec(16, 1),
        ),
        Cell(
            why="C44 TEP8 decode (B=44, K=7, V=163840, shard=20480)",
            spec=_cell_spec(8, 44),
        ),
        Cell(
            why="C104 TEP8 decode (B=104, K=7, V=163840, shard=20480)",
            spec=_cell_spec(8, 104),
        ),
        Cell(
            why="TP16 mixed greedy + sampled batch with out-of-vocab anchors",
            spec=_cell_spec(16, 6, greedy_rows=2, temperature=0.7, invalid_anchor=True),
        ),
        Cell(
            why="TP8 FP32 logits without slots (direct contiguous probs_out)",
            spec=_cell_spec(8, 4, logits_dtype=torch.float32, use_slots=False),
        ),
        Cell(
            why="TP16 no-rejection path (probs_out=None skips prob store and gather)",
            spec=_cell_spec(16, 4, store_probs=False),
        ),
    )
    note = """
    Called by ``K31DSparkWorker._sample_block_draft_tokens`` on SM103 TEP when drafting with a
    standalone GQA DSpark Markov head under ``AdvancedSamplingMode.NO_TOPK_NO_TOPP``.

    Mathematically identical to stock ``vocab_parallel.markov_sampled_chain`` on the gathered
    FP32 logits: every vocab entry uses the same global Philox counter ``(col_base + col) // 2``
    and the same 64-bit ``_gumbel_fine`` noise, the same FP32 ``base + bias`` sum, and the same
    online softmax reduction. Per-step stats travel through ``lamport_allgather`` (1-shot MNNVL
    multicast, <= 1 MiB); final FP32 probabilities travel through ``gather_vocab_fp32`` (1-shot
    or <= 4-chunk MNNVL multicast up to 32 MiB, NCCL above).
    """

    def __call__(
        self,
        local_block_logits: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        markov_w1: torch.Tensor,
        markov_w2_shard: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        probs_out: Optional[torch.Tensor],
        slots: Optional[torch.Tensor] = None,
        *,
        mapping: Optional[Mapping] = None,
        all_reduce: Optional[AllReduce] = None,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        allgather_stats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        allgather_probs_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
        keep_sharded_probs: bool = False,
        dummy_slot_row: int = 0,
        pad_slots: Optional[torch.Tensor] = None,
        offset_base_delta: int = 0,
        offset_step_span: int = 0,
        transition_bias: Optional[torch.Tensor] = None,
        parent_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused_reduce_step_fn = None
        if mapping is not None:
            resolved_tp_size = mapping.tp_size if tp_size is None else tp_size
            resolved_tp_rank = mapping.tp_rank if tp_rank is None else tp_rank
            if resolved_tp_size > 1:
                if allgather_probs_fn is None and probs_out is not None and not keep_sharded_probs:

                    def _ag_probs(buf: torch.Tensor) -> torch.Tensor:
                        return gather_vocab_fp32(buf, mapping, all_reduce)

                    allgather_probs_fn = _ag_probs

                if (
                    allgather_stats_fn is None
                    and resolved_tp_size == mapping.tp_size
                    and resolved_tp_rank == mapping.tp_rank
                ):
                    num_reqs, num_steps, shard_width = local_block_logits.shape
                    direct_stage = (
                        probs_out if (probs_out is not None and keep_sharded_probs) else None
                    )
                    if _can_use_cluster_push_markov(
                        local_block_logits,
                        markov_w1,
                        markov_w2_shard,
                        direct_stage,
                        mapping,
                        all_reduce,
                    ):
                        device = local_block_logits.device
                        n_cl = shard_width // 1024
                        ws = lamport_workspace(all_reduce, num_reqs, 2 * (4 * n_cl), one_shot=True)
                        use_pdl = get_env_enable_pdl()
                        tokens_out = torch.empty(
                            (num_reqs, num_steps), dtype=torch.int32, device=device
                        )
                        norm_out = torch.empty(
                            (num_reqs, 2 * num_steps), dtype=torch.float32, device=device
                        )
                        if probs_out is None:
                            stage_probs = None
                            stage_slots = None
                        elif keep_sharded_probs:
                            stage_probs = probs_out
                            stage_slots = slots
                        else:
                            stage_probs = torch.empty(
                                (num_reqs, num_steps, shard_width),
                                dtype=torch.float32,
                                device=device,
                            )
                            stage_slots = None
                        parent_ws = None
                        if (
                            transition_bias is not None
                            and (num_reqs, num_steps, shard_width, resolved_tp_size)
                            == (1, 7, 10240, 16)
                            and parent_input is not None
                            and parent_input.shape in ((8,), (1, 8))
                            and parent_input.device == device
                            and parent_input.dtype in (torch.int32, torch.int64)
                            and parent_input.is_contiguous()
                            and all_reduce is not None
                        ):
                            from ...kernels.spec.markov_parent_rows import parent_workspace

                            parent_ws = parent_workspace(all_reduce, mapping, device)
                        _mcp.run_markov_cluster_push_chain(
                            local_block_logits,
                            first_prev_tokens,
                            markov_w1,
                            markov_w2_shard,
                            temperatures,
                            seeds,
                            offsets,
                            stage_probs,
                            stage_slots,
                            tokens_out,
                            norm_out,
                            ws=ws,
                            tp_size=resolved_tp_size,
                            tp_rank=resolved_tp_rank,
                            greedy_threshold=greedy_threshold,
                            dummy_slot_row=dummy_slot_row,
                            pad_slots=pad_slots,
                            offset_base_delta=offset_base_delta,
                            offset_step_span=offset_step_span,
                            use_pdl=use_pdl,
                            transition_bias=transition_bias,
                            parent_input=parent_input,
                            parent_workspace=parent_ws,
                        )
                        if probs_out is not None and not keep_sharded_probs:
                            gathered = allgather_probs_fn(
                                stage_probs.reshape(num_reqs * num_steps, shard_width)
                            ).reshape(num_reqs, num_steps, shard_width * resolved_tp_size)
                            vocab = shard_width * resolved_tp_size
                            if slots is not None:
                                probs_out[slots[:num_reqs].to(torch.int64), :num_steps, :vocab] = (
                                    gathered
                                )
                            else:
                                probs_out[:num_reqs, :num_steps, :vocab] = gathered
                        return tokens_out

                if allgather_stats_fn is None:
                    num_reqs, _, shard_width = local_block_logits.shape
                    splits, _ = tp_markov_splits(num_reqs, shard_width, resolved_tp_size)
                    if _can_use_lamport_markov_reduce(
                        num_reqs, splits, markov_w1, mapping, all_reduce
                    ):
                        ws = lamport_workspace(
                            all_reduce, num_reqs, 2 * (4 * splits), one_shot=True
                        )
                        use_pdl = get_env_enable_pdl()

                        def _fused_reduce_step(
                            local_stats: torch.Tensor,
                            w1: torch.Tensor,
                            emb: torch.Tensor,
                            tokens: torch.Tensor,
                            norm: torch.Tensor,
                            vocab: int,
                            step: int,
                            write_emb: bool,
                        ) -> None:
                            _lam_mr.run_lamport_markov_reduce(
                                ws,
                                local_stats,
                                w1,
                                emb,
                                tokens,
                                norm,
                                vocab,
                                step,
                                write_emb=write_emb,
                                use_pdl=use_pdl,
                            )

                        fused_reduce_step_fn = _fused_reduce_step
                    else:

                        def _ag_stats(buf: torch.Tensor) -> torch.Tensor:
                            return lamport_allgather(buf, mapping, all_reduce)

                        allgather_stats_fn = _ag_stats
        else:
            resolved_tp_size = 1 if tp_size is None else tp_size
            resolved_tp_rank = 0 if tp_rank is None else tp_rank

        return tp_markov_sampled_chain(
            local_block_logits,
            first_prev_tokens,
            markov_w1,
            markov_w2_shard,
            temperatures,
            seeds,
            offsets,
            probs_out,
            slots,
            tp_size=resolved_tp_size,
            tp_rank=resolved_tp_rank,
            allgather_stats_fn=allgather_stats_fn,
            allgather_probs_fn=allgather_probs_fn,
            fused_reduce_step_fn=fused_reduce_step_fn,
            greedy_threshold=greedy_threshold,
            keep_sharded_probs=keep_sharded_probs,
            dummy_slot_row=dummy_slot_row,
            pad_slots=pad_slots,
            offset_base_delta=offset_base_delta,
            offset_step_span=offset_step_span,
        )

    def reference(
        self,
        shards_in_rank_order: Sequence[torch.Tensor],
        first_prev_tokens: torch.Tensor,
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        probs_out: Optional[torch.Tensor],
        slots: Optional[torch.Tensor] = None,
        *,
        greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    ) -> torch.Tensor:
        """Full-vocab reference matching stock ``vocab_parallel.markov_sampled_chain``."""
        full_logits = torch.cat([s.contiguous() for s in shards_in_rank_order], dim=-1).to(
            torch.float32
        )
        if full_logits.is_cuda and greedy_threshold == GREEDY_TEMPERATURE_THRESHOLD:
            out = (
                full_logits.new_empty(full_logits.shape, dtype=torch.float32)
                if probs_out is None
                else probs_out
            )
            return _stock_chain(
                full_logits,
                first_prev_tokens,
                markov_w1,
                markov_w2,
                temperatures,
                seeds,
                offsets,
                out,
                slots,
            )
        return markov_sampled_chain_torch_reference(
            full_logits,
            first_prev_tokens,
            markov_w1,
            markov_w2,
            temperatures,
            seeds,
            offsets,
            probs_out,
            slots,
            greedy_threshold=greedy_threshold,
        )

    def is_valid(
        self,
        local_block_logits: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        markov_w1: torch.Tensor,
        markov_w2_shard: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        probs_out: Optional[torch.Tensor],
        slots: Optional[torch.Tensor] = None,
        *,
        mapping: Optional[Mapping] = None,
        all_reduce: Optional[AllReduce] = None,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        allgather_stats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        allgather_probs_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
        keep_sharded_probs: bool = False,
        dummy_slot_row: int = 0,
        pad_slots: Optional[torch.Tensor] = None,
        offset_base_delta: int = 0,
        offset_step_span: int = 0,
        transition_bias: Optional[torch.Tensor] = None,
        parent_input: Optional[torch.Tensor] = None,
    ) -> None:
        del (
            transition_bias,
            parent_input,
            first_prev_tokens,
            temperatures,
            seeds,
            offsets,
            slots,
            allgather_stats_fn,
            allgather_probs_fn,
            greedy_threshold,
            dummy_slot_row,
            pad_slots,
            offset_base_delta,
            offset_step_span,
        )
        assert local_block_logits.dim() == 3, "local_block_logits must be [B, K, shard]"
        resolved_tp_size = (
            mapping.tp_size if mapping is not None else (1 if tp_size is None else tp_size)
        )
        resolved_tp_rank = (
            mapping.tp_rank if mapping is not None else (0 if tp_rank is None else tp_rank)
        )
        assert resolved_tp_size >= 1 and 0 <= resolved_tp_rank < resolved_tp_size
        shard = local_block_logits.shape[-1]
        assert shard % 2 == 0, "shard width must be even for 2-column Philox alignment"
        vocab = shard * resolved_tp_size
        assert markov_w1.shape[0] == vocab and markov_w2_shard.shape[0] == shard
        if probs_out is not None:
            min_width = shard if keep_sharded_probs else vocab
            assert probs_out.dtype == torch.float32 and probs_out.shape[-1] >= min_width
        group = mnnvl_group(all_reduce)
        if mapping is not None and group is not None:
            assert group[0].tp_size == mapping.tp_size, (
                "all_reduce must be built for the same TP group as mapping"
            )


k31_tp_markov_sampled_chain = K31TpMarkovSampledChain()
