# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 SM103 TEP vocab-sharded block verification for DSpark."""

from __future__ import annotations

import functools
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import mnnvl_group
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.vocab_parallel_sample import (
    philox4x32,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative.block_verification import (
    _is_distribution,
    block_acceptance_thresholds,
    block_verify,
    counter_uniforms,
)
from tensorrt_llm._torch.speculative.vocab_parallel import _MAX_VOCAB
from tensorrt_llm.mapping import Mapping

from ...kernels.spec.tp_dspark_block_verify import tp_dspark_block_verify
from ..comm.lamport_allgather import lamport_allgather
from .tp_markov_sampled_chain import VOCAB, gumbel_fine_torch


def target_probs_from_logits_torch(
    full_target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
) -> torch.Tensor:
    """Compute ``[B, K + 1, V]`` FP32 target distributions (softmax or greedy one-hot)."""
    num_reqs, num_steps, vocab = full_target_logits.shape
    logits_f32 = full_target_logits.to(torch.float32)
    temps = temperatures[:num_reqs].to(torch.float32)
    greedy = temps <= greedy_threshold
    inv_t = 1.0 / torch.where(greedy, torch.ones_like(temps), temps)
    scaled = logits_f32 * inv_t.view(num_reqs, 1, 1)
    row_max = scaled.max(dim=-1, keepdim=True).values
    shifted = torch.where(
        scaled > float("-inf"), scaled - row_max, torch.full_like(scaled, float("-inf"))
    )
    exp_s = torch.where(scaled > float("-inf"), torch.exp(shifted), torch.zeros_like(scaled))
    row_sum = exp_s.sum(dim=-1, keepdim=True)
    softmax_probs = torch.where(row_sum > 0.0, exp_s / row_sum, torch.zeros_like(exp_s))
    argmax_ids = logits_f32.argmax(dim=-1)
    onehot = F.one_hot(argmax_ids, num_classes=vocab).to(torch.float32)
    return torch.where(greedy.view(num_reqs, 1, 1), onehot, softmax_probs)


def gumbel_emitted_draw_torch(
    weights: torch.Tensor,
    full_target_logits: torch.Tensor,
    accepted_len: torch.Tensor,
    usable_residual: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    *,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
) -> torch.Tensor:
    """Exact PyTorch mirror of Pass 3's 64-bit Philox Gumbel-max emitted-token draw."""
    num_reqs, vocab = weights.shape
    device = weights.device
    temps = temperatures[:num_reqs].to(torch.float32)
    greedy = temps <= greedy_threshold
    inv_t = 1.0 / torch.where(greedy, torch.ones_like(temps), temps)

    row_idx = accepted_len.to(torch.int64).view(num_reqs, 1, 1).expand(num_reqs, 1, vocab)
    row_logits = full_target_logits.gather(1, row_idx).squeeze(1).to(torch.float32)
    greedy_tok = row_logits.argmax(dim=-1)

    scaled = row_logits * inv_t.unsqueeze(-1)
    row_max = scaled.max(dim=-1, keepdim=True).values
    log_p = torch.where(
        scaled > float("-inf"), scaled - row_max, torch.full_like(scaled, float("-inf"))
    )
    log_res = torch.where(
        weights > 0.0,
        torch.log(torch.clamp(weights, min=1e-45)),
        torch.full_like(weights, float("-inf")),
    )
    log_w = torch.where(usable_residual.unsqueeze(-1), log_res, log_p)

    seed_col = seeds[:num_reqs].to(torch.int64).view(num_reqs, 1)
    off_col = offsets[:num_reqs].to(torch.int64).view(num_reqs, 1)
    groups = torch.arange((vocab + 1) // 2, dtype=torch.int64, device=device).view(1, -1)
    zeros = torch.zeros((num_reqs, 1), dtype=torch.int64, device=device)
    r0, r1, r2, r3 = philox4x32(
        seed_col, groups, off_col & 0xFFFFFFFF, (off_col >> 32) & 0xFFFFFFFF, zeros
    )
    noise = torch.stack((gumbel_fine_torch(r0, r1), gumbel_fine_torch(r2, r3)), dim=-1)
    noise = noise.reshape(num_reqs, -1)[:, :vocab]

    scores = torch.where(
        log_w > float("-inf"), log_w + noise, torch.full_like(log_w, float("-inf"))
    )
    sampled_tok = scores.argmax(dim=-1)
    return torch.where(greedy, greedy_tok, sampled_tok)


def block_verify_torch_reference(
    full_target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    full_draft_probs: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    slots: Optional[torch.Tensor] = None,
    *,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-vocab PyTorch reference via stock ``block_verification.block_verify``.

    Uses stock ``counter_uniforms`` and ``block_verify`` for acceptance decisions and residual
    construction, paired with the exact 64-bit Philox Gumbel-max emitted-token sampler so that
    both ``accepted_tokens`` and ``num_accepted_tokens`` match ``tp_dspark_block_verify``.
    """
    num_reqs, num_steps, vocab = full_target_logits.shape
    num_drafts = num_steps - 1
    device = full_target_logits.device
    if num_reqs == 0:
        return (
            torch.empty((0, num_steps), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )

    if slots is not None:
        draft_probs = full_draft_probs[slots[:num_reqs].to(torch.int64), :num_drafts, :vocab]
    else:
        draft_probs = full_draft_probs[:num_reqs, :num_drafts, :vocab]

    target_probs = target_probs_from_logits_torch(
        full_target_logits, temperatures, greedy_threshold=greedy_threshold
    )
    uniforms = counter_uniforms(seeds[:num_reqs], offsets[:num_reqs], num_drafts)

    # Capture accepted_len and usable mask from stock block_acceptance_thresholds so
    # sample_emitted mirrors Pass 3's un-underflowed log-softmax branch for bonus/fallback rows.
    log_w, h = block_acceptance_thresholds(draft_tokens, draft_probs, target_probs)
    positions = torch.arange(1, num_drafts + 1, dtype=torch.int64, device=device)
    accepted_len = (positions * (uniforms <= h.to(torch.float64))).amax(-1)
    row = accepted_len.view(-1, 1, 1)
    p_row = target_probs.gather(1, row.expand(-1, 1, vocab)).squeeze(1).float()
    q_row = (
        draft_probs.gather(1, row.clamp(max=num_drafts - 1).expand(-1, 1, vocab)).squeeze(1).float()
    )
    log_w_prev = torch.cat([torch.zeros_like(log_w[:, :1]), log_w], dim=1).gather(
        1, accepted_len.view(-1, 1)
    )
    is_bonus = accepted_len == num_drafts
    raw_residual = (log_w_prev.exp() * p_row - q_row).clamp_min(0.0)
    usable_residual = (~is_bonus) & _is_distribution(q_row) & (raw_residual.sum(-1) > 0.0)

    def _sample_emitted(weights: torch.Tensor) -> torch.Tensor:
        return gumbel_emitted_draw_torch(
            weights,
            full_target_logits,
            accepted_len,
            usable_residual,
            temperatures,
            seeds,
            offsets,
            greedy_threshold=greedy_threshold,
        )

    return block_verify(
        draft_tokens,
        draft_probs,
        target_probs,
        uniforms,
        sample_emitted=_sample_emitted,
    )


@functools.lru_cache(maxsize=16)
def _is_sm103_device(device_index: Optional[int]) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 3)


def _cell_spec(tp_size: int, batch: int, steps: int = 7, **overrides) -> dict:
    spec = dict(
        tp_size=tp_size,
        batch=batch,
        steps=steps,
        vocab=VOCAB,
        logits_dtype=torch.bfloat16,
        temperature=1.0,
        greedy_rows=0,
        use_slots=True,
        invalid_q_row=False,
    )
    spec.update(overrides)
    return spec


_VERIFY_EXCHANGE_UNAVAILABLE = object()


def is_tp16_verify_exchange_ready(all_reduce, mapping, logits_local: torch.Tensor) -> bool:
    """Non-allocating check: True iff the private TP16 verify exchange is live and usable
    for ``(all_reduce, mapping, logits_local)`` (explicitly rejecting ``_VERIFY_EXCHANGE_UNAVAILABLE``)."""
    if (
        all_reduce is None
        or mapping is None
        or mapping.tp_size != 16
        or tuple(logits_local.shape) != (8, 10240)
        or not logits_local.is_cuda
    ):
        return False
    saved = getattr(all_reduce, "_k31_verify_exchange", None)
    if saved is None or saved is _VERIFY_EXCHANGE_UNAVAILABLE:
        return False
    group = mnnvl_group(all_reduce)
    return (
        group is not None
        and group[0].tp_size == 16
        and group[0].tp_rank == mapping.tp_rank
        and _is_sm103_device(logits_local.device.index)
    )


def _verify_exchange(all_reduce, mapping, logits, resolved_tp_size: int, resolved_tp_rank: int):
    """Reserve the three small verify exchanges on the serving TP group before capture.

    Returns ``(mc_ptr, uc_ptr, epochs)`` on success, or ``None`` (falling back uniformly to
    ``lamport_allgather`` on all ranks) when ineligible, capturing cold, or workspace init fails.
    """
    if (
        all_reduce is None
        or mapping is None
        or resolved_tp_size != 16
        or mapping.tp_size != 16
        or resolved_tp_rank != mapping.tp_rank
        or logits.shape != (1, 8, 10240)
        or not logits.is_cuda
    ):
        return None
    group = mnnvl_group(all_reduce)
    if (
        group is None
        or group[0].tp_size != resolved_tp_size
        or group[0].tp_rank != resolved_tp_rank
        or not _is_sm103_device(logits.device.index)
    ):
        return None
    saved = getattr(all_reduce, "_k31_verify_exchange", None)
    if saved is _VERIFY_EXCHANGE_UNAVAILABLE:
        return None
    if saved is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from tensorrt_llm._torch.distributed import ops as dist_ops

        comm = dist_ops._get_mnnvl_workspace_comm(mapping)
        candidate = None
        local_ok = False
        try:
            handle = dist_ops._make_mnnvl_mcast_buffer(
                comm, 65536, mapping, dist_ops.use_mnnvl_fabric_handle(mapping)
            )
            local = handle.get_uc_buffer(mapping.tp_rank, (16384,), torch.uint8, 0)
            multicast = handle.get_mc_buffer((16384,), torch.uint8, 0)
            local.zero_()
            epochs = torch.zeros(16, device=logits.device, dtype=torch.int32)
            torch.cuda.synchronize(logits.device)
            candidate = (handle, multicast, local, epochs, comm)
            local_ok = True
        except Exception:
            local_ok = False
        if not dist_ops._mnnvl_workspace_all_succeeded(comm, local_ok) or candidate is None:
            all_reduce._k31_verify_exchange = _VERIFY_EXCHANGE_UNAVAILABLE
            return None
        saved = candidate
        all_reduce._k31_verify_exchange = saved
    return saved[1].data_ptr(), saved[2].data_ptr(), saved[3]


class K31TpDSparkBlockVerify(OpWrapper):
    """Vocab-sharded block verification for DSpark on SM103 TEP.

    Eliminates both the full-vocabulary target logits gather and the full-vocabulary draft
    probabilities gather during plain-TP ``NO_TOPK_NO_TOPP`` block verification. Each TP rank
    keeps its ``[B, K + 1, V / TP]`` target logits shard and ``[slots, K, V / TP]`` draft
    probabilities shard local, exchanging only three tiny MNNVL Lamport FP32 summaries
    (``[B * (K + 1), 4]``, ``[B, pad4(2 * K)]``, and ``[B, 4]``) across TP to compute the exact
    Algorithm 2 acceptance thresholds, deterministic ``counter_uniforms`` acceptance lengths, and
    64-bit Philox Gumbel-max emitted/bonus token.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP1 single-rank equivalence against stock block_verify (B=4, K=7)",
            spec=_cell_spec(1, 4),
        ),
        Cell(
            why="C1 TEP16 low-latency decode verify (B=1, K=7, V=163840, shard=10240)",
            spec=_cell_spec(16, 1),
        ),
        Cell(
            why="C44 TEP8 decode verify (B=44, K=7, V=163840, shard=20480)",
            spec=_cell_spec(8, 44),
        ),
        Cell(
            why="C104 TEP8 decode verify (B=104, K=7, V=163840, shard=20480)",
            spec=_cell_spec(8, 104),
        ),
        Cell(
            why="TP16 mixed greedy + sampled batch with slot-indexed draft probs",
            spec=_cell_spec(16, 6, greedy_rows=2, temperature=0.8),
        ),
        Cell(
            why="TP8 FP32 target logits without slots (direct contiguous draft probs)",
            spec=_cell_spec(8, 4, logits_dtype=torch.float32, use_slots=False),
        ),
        Cell(
            why="TP16 K=1 single-draft edge case",
            spec=_cell_spec(16, 4, steps=1, temperature=0.9),
        ),
        Cell(
            why="TP8 invalid/non-distribution draft proposal fallback safety",
            spec=_cell_spec(8, 4, invalid_q_row=True),
        ),
    )
    note = """
    Called by ``K31DSparkWorker.sample_and_accept_draft_tokens`` on SM103 TEP for generation-only
    plain-TP ``NO_TOPK_NO_TOPP`` decode batches with ``use_rejection_sampling=True``,
    ``rejection_sample_method="block"``, and no guided decoder, penalties, or watermark active.

    Mathematically identical to ``block_verification.block_verify`` (Sun et al., 2024 Algorithm 2):
    target probabilities use online softmax over ``logits / T`` (exact one-hot at global argmax for
    ``T <= GREEDY_TEMPERATURE_THRESHOLD``), acceptance thresholds ``h_j`` use the exact capped
    running ratios ``w_j`` and look-ahead residual masses ``r_j`` (including ``_is_distribution``
    guards), acceptance decisions hash ``(seed, offset)`` with the exact ``counter_uniforms``
    lowbias32 function, and the emitted/bonus token is drawn via 64-bit Philox Gumbel-max keyed by
    global vocab index ``col_base + col``. All three TP exchanges travel through 1-shot MNNVL
    ``lamport_allgather`` (<= 1 MiB) with zero host syncs (CUDA-graph capturable).
    """

    def __call__(
        self,
        local_target_logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        local_draft_probs: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        slots: Optional[torch.Tensor] = None,
        *,
        mapping: Optional[Mapping] = None,
        all_reduce: Optional[AllReduce] = None,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        allgather_stats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mapping is not None:
            resolved_tp_size = mapping.tp_size if tp_size is None else tp_size
            resolved_tp_rank = mapping.tp_rank if tp_rank is None else tp_rank
        else:
            resolved_tp_size = 1 if tp_size is None else tp_size
            resolved_tp_rank = 0 if tp_rank is None else tp_rank

        exchange = (
            _verify_exchange(
                all_reduce, mapping, local_target_logits, resolved_tp_size, resolved_tp_rank
            )
            if allgather_stats_fn is None
            else None
        )
        if mapping is not None and resolved_tp_size > 1 and allgather_stats_fn is None:

            def _ag_stats(buf: torch.Tensor) -> torch.Tensor:
                return lamport_allgather(buf, mapping, all_reduce)

            allgather_stats_fn = _ag_stats

        parallel_positions = (
            local_target_logits.shape[0] == 1
            and local_target_logits.shape[1] == 8
            and resolved_tp_size == 16
            and local_target_logits.is_cuda
            and _is_sm103_device(local_target_logits.device.index)
        )
        return tp_dspark_block_verify(
            local_target_logits,
            draft_tokens,
            local_draft_probs,
            temperatures,
            seeds,
            offsets,
            slots,
            tp_size=resolved_tp_size,
            tp_rank=resolved_tp_rank,
            allgather_stats_fn=allgather_stats_fn,
            greedy_threshold=greedy_threshold,
            parallel_positions=parallel_positions,
            exchange=exchange,
        )

    def reference(
        self,
        target_logit_shards: Sequence[torch.Tensor],
        draft_tokens: torch.Tensor,
        draft_prob_shards: Sequence[torch.Tensor],
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        slots: Optional[torch.Tensor] = None,
        *,
        greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-vocab reference matching stock ``block_verification.block_verify``."""
        full_target_logits = torch.cat([s.contiguous() for s in target_logit_shards], dim=-1)
        full_draft_probs = torch.cat([s.contiguous() for s in draft_prob_shards], dim=-1)
        return block_verify_torch_reference(
            full_target_logits,
            draft_tokens,
            full_draft_probs,
            temperatures,
            seeds,
            offsets,
            slots,
            greedy_threshold=greedy_threshold,
        )

    def is_valid(
        self,
        local_target_logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        local_draft_probs: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        slots: Optional[torch.Tensor] = None,
        *,
        mapping: Optional[Mapping] = None,
        all_reduce: Optional[AllReduce] = None,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        allgather_stats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    ) -> None:
        del greedy_threshold
        assert local_target_logits.dim() == 3, "local_target_logits must be [B, K + 1, shard]"
        assert draft_tokens.dim() == 2, "draft_tokens must be [B, K]"
        assert local_draft_probs.dim() == 3, (
            "local_draft_probs must be [slots_or_B, >= K, >= shard]"
        )
        num_reqs, num_steps, shard = local_target_logits.shape
        num_drafts = num_steps - 1
        assert num_drafts >= 1, "block verification requires at least one draft position"
        assert draft_tokens.shape == (num_reqs, num_drafts)
        dev = local_target_logits.device
        assert draft_tokens.device == dev and local_draft_probs.device == dev
        assert temperatures.device == dev and temperatures.numel() >= num_reqs
        assert seeds.device == dev and seeds.numel() >= num_reqs
        assert offsets.device == dev and offsets.numel() >= num_reqs
        if slots is not None:
            assert slots.device == dev and slots.numel() >= num_reqs
        if mapping is not None:
            resolved_tp_size = mapping.tp_size if tp_size is None else tp_size
            resolved_tp_rank = mapping.tp_rank if tp_rank is None else tp_rank
        else:
            resolved_tp_size = 1 if tp_size is None else tp_size
            resolved_tp_rank = 0 if tp_rank is None else tp_rank
        assert resolved_tp_size >= 1 and 0 <= resolved_tp_rank < resolved_tp_size
        assert shard % 2 == 0, "shard width must be even for 2-column Philox alignment"
        assert shard * resolved_tp_size < _MAX_VOCAB
        assert local_draft_probs.dtype == torch.float32
        assert local_draft_probs.shape[1] >= num_drafts and local_draft_probs.shape[2] >= shard
        group = mnnvl_group(all_reduce)
        if mapping is not None and group is not None and allgather_stats_fn is None:
            assert group[0].tp_size == resolved_tp_size and group[0].tp_rank == resolved_tp_rank, (
                "all_reduce must match the resolved TP group and rank"
            )


k31_tp_dspark_block_verify = K31TpDSparkBlockVerify()
