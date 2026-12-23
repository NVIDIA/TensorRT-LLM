# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The DFlash 2 sampled path walk and its draft distributions, in one launch.

Rejection sampling drafts each block position under the token drawn before it
(``dflash2_sample_candidate_paths`` with ``DFlashWorker._sample_dflash2_block``'s
``sample_step``). Per position the built-in runs a gather of the lattice row
under the predecessor, ``nan_to_num``, the rows' Philox offsets, the shipped
fused sampler with probabilities (``fused_sample_from_logits_with_probs``: one
CTA of 1024 threads, or 512 above 128 rows, per ``top_k``-wide row) and a clamp
of the drawn index; then a gather of the drawn candidates' vocabulary ids and a
scatter of every position's distribution into the slot-indexed ``draft_probs``.

``draft_path_sample`` (``_head_sampler/draft_path_sample.cuh``) runs one CTA of
the shipped block per request through every position: it writes the position's
row with the built-in's single FP32 add and ``nan_to_num`` and the rows' offsets
into scratch shaped as the built-in's tensors, calls the shipped sampler body on
them (row ``b`` is ``blockIdx.x == b`` in both, as in the shipped launch), and
keeps the clamped index as the next predecessor. Tokens, distributions and
``draft_probs`` writes are the built-in's bit for bit.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

#: ``MUSESPARK_OPEN_DRAFT_PATH_SAMPLE_BLOCK``: the walk's threads per request. Unset or 0: the shipped
#: sampler's block of the call (1024 up to 128 requests, else 512). 256: a 256-thread CTA per request,
#: the same bits (``_head_sampler/head_sampler.cu``: the top_k-wide row's elements sit on the first
#: threads at any block that holds them, the other threads carry the reductions' identities, and the
#: threshold search's 256 buckets need 256 threads), fewer warps at each of the walk's block barriers.
#: 512 / 1024: that shipped block at every row count. 32: one warp walks each neutral request (no top-k below
#: top_k, no top-p, no min-p) with the request's scores staged in shared memory, the same bits (warp 0 runs the
#: block's reduce and scan on the lanes that hold the row; ``draftPathSampleWarpKernel``); any other request
#: runs the 256-thread body. 16: every (position, predecessor) row of a neutral request evaluated at once (the
#: same statements on 4-lane groups) and the Philox draws up front, then a one-thread walk of that table
#: (``draftPathSampleTableKernel``); the same bits.
BLOCK_ENV = "MUSESPARK_OPEN_DRAFT_PATH_SAMPLE_BLOCK"
BLOCKS = (0, 16, 32, 256, 512, 1024)


def configured_block() -> int:
    """``BLOCK_ENV`` as an int of ``BLOCKS`` (0 when unset).

    Raises:
        ValueError: for any other value.
    """
    raw = os.environ.get(BLOCK_ENV, "").strip()
    block = int(raw) if raw else 0
    if block not in BLOCKS:
        raise ValueError(f"{BLOCK_ENV} must be one of {BLOCKS}, got {raw!r}")
    return block


class DraftPathSample(OpWrapper):
    """Sampled DFlash 2 draft tokens from the selector's lattice.

        edges          [B, K, top_k, top_k] fp32: the einsum ``bilinear[b, t, pred, cand]``
                       (without the unary term), contiguous
        unary          [B, K, top_k] fp32, contiguous
        candidate_ids  [B, K, top_k] int64 vocab ids, contiguous
        temperatures, top_ks, top_ps, min_ps
                       per-request sampling parameters ([>= B]; fp32, int32, fp32, fp32)
        seed, offset   [>= B] int64: each request's Philox seed and offset-window base
        slot_base, slot_span
                       position ``t`` draws at ``offset + (slot_base + t) * slot_span``
        draft_probs, slots
                       optional: ``[slots, >= K, vocab]`` fp32 rows (unit vocab stride) and
                       ``[>= B]`` int64 slot ids; position ``t``'s distribution is written to
                       ``draft_probs[slots[b], t, candidate_ids[b, t]]``. The caller zeroes
                       those rows first, as the built-in does.

    Returns ``(tokens, proposal)``: ``[B, K]`` int32 draft tokens and the
    ``[B, K, top_k]`` fp32 distributions they were drawn from (a view).
    """

    ARCHS = frozenset({Arch.SM_107})
    #: ``draft_path_sample_lattice`` instead of the served launch (``head_tail.install``, ``MUSESPARK_OPEN_DRAFT_HEAD_TAIL=1``).
    force_lattice = False
    #: ``MUSESPARK_OPEN_DRAFT_HEAD_TAIL=shadow``: the tail whose counters record lattice-vs-served mismatches.
    shadow_tail = None

    note = """
    Metadata consumed: none. One launch: grid B x 1024 threads (512 above 128
    requests), the shipped sampler block of a B-row call. Needs the head sampler
    library loaded (``head_sampler.load_library``).

    Call site: ``ShardedDraftHeadDFlashWorker._sample_dflash2_block`` under the
    ``draft_head_sampled`` fast path (``kernels/draft_head/head.py``).

    Numerics: bitwise the built-in sampled walk, by construction (the same
    single FP32 add and ``nan_to_num``, the shipped kernel body on rows,
    parameters, offsets and alignment the built-in's call has) and by test.

    Not certified: torch.compile.
    """

    def __call__(
        self,
        edges: torch.Tensor,
        unary: torch.Tensor,
        candidate_ids: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
        slot_base: int,
        slot_span: int,
        draft_probs: Optional[torch.Tensor] = None,
        slots: Optional[torch.Tensor] = None,
        block: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        library = torch.ops.musespark_open_sm107_head_sampler
        op = library.draft_path_sample_lattice if self.force_lattice else library.draft_path_sample
        shadow = self.shadow_tail
        if shadow is not None:
            # The lattice first, then the served launch: the served chain's draft_probs writes are the last ones.
            lattice_tokens, lattice_probs = library.draft_path_sample_lattice(
                edges,
                unary,
                candidate_ids,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed,
                offset,
                slot_base,
                slot_span,
                draft_probs,
                slots,
                block,
            )
            op = library.draft_path_sample
        tokens, probs = op(
            edges,
            unary,
            candidate_ids,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed,
            offset,
            slot_base,
            slot_span,
            draft_probs,
            slots,
            block,
        )
        if shadow is not None:
            shadow.shadow_compare(2, (tokens, lattice_tokens), (probs, lattice_probs))
        return tokens, probs.transpose(0, 1)

    def lattice_cq(
        self,
        edges: torch.Tensor,
        unary: torch.Tensor,
        candidate_ids: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
        slot_base: int,
        slot_span: int,
        cq_ids: torch.Tensor,
        cq_p: torch.Tensor,
        cq_valid: torch.Tensor,
        slots: torch.Tensor,
        block: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The lattice form that also writes rs_fast's compact-q records of every request's slot.

        ``cq_ids[slots[b], t] = candidate_ids[b, t]`` (int32), ``cq_p[slots[b], t]`` = position ``t``'s distribution
        and ``cq_valid[slots[b]] = 1``: rs_fast's three writes after ``draft_path_sample``, in the walk kernel.
        ``block`` as in ``forward`` (``BLOCK_ENV``; the lattice rows take 256 threads at block 256 and top_k <= 16).
        """
        tokens, probs = torch.ops.musespark_open_sm107_head_sampler.draft_path_sample_lattice_cq(
            edges,
            unary,
            candidate_ids,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed,
            offset,
            slot_base,
            slot_span,
            cq_ids,
            cq_p,
            cq_valid,
            slots,
            block,
        )
        return tokens, probs.transpose(0, 1)

    def reference(
        self,
        edges: torch.Tensor,
        unary: torch.Tensor,
        candidate_ids: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
        slot_base: int,
        slot_span: int,
        draft_probs: Optional[torch.Tensor] = None,
        slots: Optional[torch.Tensor] = None,
        block: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The built-in sampled walk and its ``draft_probs`` scatter, without the zeroing.

        ``dflash2_sample_candidate_paths`` with ``DFlashWorker._sample_dflash2_block``'s
        ``sample_step`` (fused sampling mode), then that method's token gather and scatter.
        """
        from tensorrt_llm._torch.models.modeling_dflash import dflash2_sample_candidate_paths

        requests, positions, _ = unary.shape
        params = (temperatures[:requests], top_ks[:requests], top_ps[:requests], min_ps[:requests])

        def sample_step(step: int, scores: torch.Tensor):
            scores = scores.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            step_offset = offset[:requests] + (slot_base + step) * slot_span
            return torch.ops.trtllm.fused_sample_from_logits_with_probs(
                scores, *params, seed[:requests], step_offset
            )

        edge_scores = unary.float()[:, :, None] + edges
        chosen, proposal = dflash2_sample_candidate_paths(edge_scores, sample_step)
        tokens = candidate_ids.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
        if draft_probs is not None:
            steps = torch.arange(positions, device=edges.device)
            draft_probs[slots[:requests, None, None], steps[:, None], candidate_ids] = proposal
        return tokens.to(torch.int32), proposal

    def is_valid(
        self,
        edges: torch.Tensor,
        unary: torch.Tensor,
        candidate_ids: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
        slot_base: int,
        slot_span: int,
        draft_probs: Optional[torch.Tensor] = None,
        slots: Optional[torch.Tensor] = None,
        block: int = 0,
    ) -> None:
        if unary.dim() != 3 or unary.dtype != torch.float32 or not unary.is_contiguous():
            raise ValueError("unary must be contiguous fp32 [B, K, top_k]")
        requests, positions, top_k = unary.shape
        if tuple(edges.shape) != (requests, positions, top_k, top_k):
            raise ValueError(f"edges {tuple(edges.shape)} != [B, K, top_k, top_k]")
        if edges.dtype != torch.float32 or not edges.is_contiguous():
            raise ValueError("edges must be contiguous fp32")
        if candidate_ids.shape != unary.shape or candidate_ids.dtype != torch.int64:
            raise ValueError("candidate_ids must be int64 [B, K, top_k]")
        if not candidate_ids.is_contiguous():
            raise ValueError("candidate_ids must be contiguous")
        if (draft_probs is None) != (slots is None):
            raise ValueError("draft_probs and slots go together")
        if block not in BLOCKS:
            raise ValueError(f"block must be one of {BLOCKS}, got {block}")
        if draft_probs is not None and (
            draft_probs.dim() != 3
            or draft_probs.stride(-1) != 1
            or draft_probs.shape[1] < positions
        ):
            raise ValueError("draft_probs must be [slots, >= K, vocab] with unit vocab stride")


draft_path_sample = DraftPathSample()
