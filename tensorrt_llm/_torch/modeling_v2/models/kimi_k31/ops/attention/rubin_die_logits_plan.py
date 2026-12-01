# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSA indexer on Rubin: the per-die plan of the die-aware FP8 paged MQA logits.

Rubin has two dies, each with its own half of the HBM; a read of the other half crosses the
die-to-die link. The logits scan streams every key of every request, so with the index-K pages spread
over both halves about half of its bytes cross the link. ``rubin_fp8_paged_mqa_logits`` with a
``die_plan`` lets every die score only the pages held in its own half. This entry builds that plan
from the block table and the die of every physical page: per die, the request's pages on that die
(physical and logical), their key counts and the schedule over that die's SMs.

The page table and the pool placement are shared by the indexer layers, so one plan serves every
layer of a step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata as _deep_gemm_paged_metadata

from ...kernels.moe.rubin_die_locality import pack_sm_die_words, sm_die_table

#: The block_kv the logits schedule is built with, whatever the KV page size.
SCHEDULE_BLOCK_KV = 64
#: Keys of one unit of the logits schedule: two 128-key compute tiles.
SPLIT_KV = 256


@dataclass
class RubinDieLogitsPlan:
    """The die-aware logits launch's per-die operands; ``die`` indexes dim 0 of every table.

    block_table  int32 [2, B, P]: request b's pages on die d, in logical order, then copies of the
                 last one up to a whole 256-key split.
    page_pos     int32 [2, B, P]: the logical page index of every block_table entry.
    context_lens int32 [2, B]: the keys of request b's padded list on die d (whole splits).
    schedule_meta int32 [2, max die SMs + 1, 2]: die d's schedule over its own SMs.
    die_state    int32 [8]: the kernel's ticket counters (0, 1) and finished CTAs (2); the last
                 CTA of every launch rearms them.
    die_sms      the SM count of each die.
    die_sm_words the die of every ``%smid`` (bit s % 32 of word s // 32), compiled into the kernel.
    """

    block_table: torch.Tensor
    page_pos: torch.Tensor
    context_lens: torch.Tensor
    schedule_meta: torch.Tensor
    die_state: torch.Tensor
    die_sms: tuple[int, int]
    die_sm_words: tuple[int, ...]


def die_sm_words(device_index: int) -> tuple[tuple[int, ...], tuple[int, int]]:
    """The die of every ``%smid`` of ``device_index`` as 32-bit words and each die's SM count,
    from the family's measured SM -> die table. Call before CUDA graph capture."""
    table = sm_die_table(device_index)
    if table is None:
        raise RuntimeError(f"device {device_index} has no measured SM -> die table")
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    counts = (table.count(0), table.count(1))
    assert sum(counts) == sms, f"SM -> die table covers {sum(counts)} of {sms} SMs"
    return pack_sm_die_words(table), counts


def allocate_plan(batch: int, max_pages: int, device_index: int) -> RubinDieLogitsPlan:
    """Persistent plan buffers for up to ``batch`` requests of ``max_pages`` pages (fixed addresses
    for CUDA graphs)."""
    device = torch.device("cuda", device_index)
    words, die_sms = die_sm_words(device_index)
    pages = -(-max_pages // 4) * 4
    return RubinDieLogitsPlan(
        block_table=torch.zeros(2, batch, pages, dtype=torch.int32, device=device),
        page_pos=torch.zeros(2, batch, pages, dtype=torch.int32, device=device),
        context_lens=torch.zeros(2, batch, dtype=torch.int32, device=device),
        schedule_meta=torch.zeros(2, max(die_sms) + 1, 2, dtype=torch.int32, device=device),
        die_state=torch.zeros(8, dtype=torch.int32, device=device),
        die_sms=die_sms,
        die_sm_words=words,
    )


def _spec(batch, lens, tokens_per_block=64, die_layout="random", **overrides) -> dict:
    """``lens``: (low, high) key counts per request. ``die_layout``: how the pool's pages map to
    dies (``random``, ``halves``: the first half of the pool on die 0, ``one``: all on die 0)."""
    spec = dict(
        batch=batch, lens=tuple(lens), tokens_per_block=tokens_per_block, die_layout=die_layout
    )
    spec.update(overrides)
    return spec


class BuildRubinDieLogitsPlan(OpWrapper):
    """Fills ``plan`` (``allocate_plan``) for requests of ``context_lens`` (int32 [B]) keys on the
    pages ``block_table`` (int32 [B, >= ceil(len / P)]) of P = ``tokens_per_block`` keys, where
    page ``p`` of the pool lives on die ``page_die[p]`` (int32 [pages], 0 or 1), and returns it.

    Request b's pages on die d are its logical pages ``j < ceil(len_b / P)`` with
    ``page_die[block_table[b, j]] == d``, in increasing j: ``page_pos[d, b, i]`` is the i-th of
    them and ``block_table[d, b, i]`` its physical page. A request with no page on d takes its page
    0 there instead, so every die scores at least one page of every request. The list is padded to
    whole 256-key splits by repeating its last page, and ``context_lens[d, b]`` counts the padded
    list's keys: the kernel always scores whole splits, and a tile past ``context_lens`` would load
    page 0 into a repeat's columns, so the repeats keep every tile a real one and a repeated key is
    written twice with the same bits. ``schedule_meta[d]`` is the schedule of ``context_lens[d]``
    over die d's SMs.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one request, one page: both dies score page 0", spec=_spec(1, (1, 1))),
        Cell(
            why="TEP8 GEN verify b1: one long context split over both dies",
            spec=_spec(1, (200000, 262144)),
        ),
        Cell(
            why="DEP16 GEN verify b12 on pages placed at random",
            spec=_spec(12, (24000, 64000)),
        ),
        Cell(
            why="pool halves: whole requests on one die, the other die gets page 0 only",
            spec=_spec(16, (3000, 24000), die_layout="halves"),
        ),
        Cell(
            why="every page on die 0: die 1 scores one page per request",
            spec=_spec(8, (3000, 9000), die_layout="one"),
        ),
    )
    note = """
    ARCHS lists what was driven: sm_107 (VR200).

    The plan is built once per step and read by every indexer layer's logits launch, which takes
    it as ``die_plan``. ``page_die`` is a property of the pool, not of the step: the KV cache pool
    must be allocated so that every page lives in one die's HBM half and its die is known.

    Placement only decides which die reads a page. Any ``page_die`` gives the plain kernel's
    logits; a page on the other die than ``page_die`` says is read across the link. The
    schedule builder is DeepGEMM's (the same partition as ``get_paged_mqa_logits_metadata``), over
    each die's SM count rather than the device's.

    The torch path is graph-capturable: no host synchronization, fixed-shape buffers.
    """

    def __call__(
        self,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        page_die: torch.Tensor,
        tokens_per_block: int,
        plan: RubinDieLogitsPlan,
    ) -> RubinDieLogitsPlan:
        batch = context_lens.shape[0]
        width = plan.block_table.shape[2]
        cols = torch.arange(width, device=block_table.device, dtype=torch.int32)
        table = torch.zeros(batch, width, dtype=torch.int32, device=block_table.device)
        used = min(width, block_table.shape[1])
        table[:, :used] = block_table[:, :used]
        pages = (context_lens + tokens_per_block - 1) // tokens_per_block
        valid = cols[None, :] < pages[:, None]
        # Entries past a request's pages may hold stale or padding ids.
        die = page_die[torch.where(valid, table, 0).long()]
        for d, sms in enumerate(plan.die_sms):
            on_die = valid & (die == d)
            count = on_die.sum(1, dtype=torch.int32)
            empty = count == 0
            on_die |= empty[:, None] & (cols == 0)[None, :]
            count = torch.where(empty, 1, count)
            slot = on_die.cumsum(1, dtype=torch.int32) - 1
            dst = torch.where(on_die, slot, width).long()
            pos = torch.zeros(batch, width + 1, dtype=torch.int32, device=block_table.device)
            pos.scatter_(1, dst, cols.expand(batch, width))
            last = pos.gather(1, (count - 1).long()[:, None])
            pos = torch.where(cols[None, :] < count[:, None], pos[:, :width], last)
            plan.page_pos[d, :batch].copy_(pos)
            plan.block_table[d, :batch].copy_(table.gather(1, pos.long()))
            split_pages = SPLIT_KV // tokens_per_block
            padded = (count + split_pages - 1) // split_pages * split_pages
            plan.context_lens[d, :batch].copy_(padded * tokens_per_block)
            schedule = _deep_gemm_paged_metadata(
                plan.context_lens[d, :batch].reshape(-1, 1), SCHEDULE_BLOCK_KV, sms
            )
            plan.schedule_meta[d, : sms + 1].copy_(schedule, non_blocking=True)
        return plan

    def reference(
        self,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        page_die: torch.Tensor,
        tokens_per_block: int,
        plan: RubinDieLogitsPlan,
    ) -> dict:
        """The per-die page lists (padded), key counts and schedules in Python integers: the
        contract covers the first ``context_lens[d, b]`` // P entries of each list."""
        table, lens, dies = block_table.tolist(), context_lens.tolist(), page_die.tolist()
        split_pages = SPLIT_KV // tokens_per_block
        out = dict(page_pos=[], block_table=[], context_lens=[], schedule_meta=[])
        for d, sms in enumerate(plan.die_sms):
            pos = []
            for b, length in enumerate(lens):
                pages = -(-length // tokens_per_block)
                mine = [j for j in range(pages) if dies[table[b][j]] == d] or [0]
                pos.append(mine + mine[-1:] * (-len(mine) % split_pages))
            counts = [len(p) * tokens_per_block for p in pos]
            out["page_pos"].append(pos)
            out["block_table"].append([[table[b][j] for j in p] for b, p in enumerate(pos)])
            out["context_lens"].append(counts)
            out["schedule_meta"].append(_schedule_reference(counts, sms))
        return out

    def is_valid(
        self,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        page_die: torch.Tensor,
        tokens_per_block: int,
        plan: RubinDieLogitsPlan,
    ) -> None:
        # The kernel's compute tile is 128 keys: whole pages per tile, at most two pages per tile.
        assert tokens_per_block in (64, 128), f"tokens_per_block={tokens_per_block}"
        batch, width = plan.page_pos.shape[1:]
        assert context_lens.shape[0] <= batch, "more requests than the plan holds"
        pages = (int(context_lens.max()) + tokens_per_block - 1) // tokens_per_block
        # Every logical page, plus the repeats up to a whole split, needs a slot.
        split_pages = SPLIT_KV // tokens_per_block
        assert -(-pages // split_pages) * split_pages <= width, (
            f"{pages} pages exceed the plan's {width} slots"
        )
        assert block_table.dtype == torch.int32 and page_die.dtype == torch.int32
        assert bool(((page_die == 0) | (page_die == 1)).all()), "page_die must be 0 or 1"


def _schedule_reference(counts: list[int], num_sms: int) -> list[tuple[int, int]]:
    """DeepGEMM's partition of ceil(count / 256) units per request over ``num_sms`` CTAs."""
    prefix, total = [], 0
    for count in counts:
        total += -(-count // SPLIT_KV)
        prefix.append(total)
    quota, rem = divmod(total, num_sms)
    rows = []
    for sm in range(num_sms + 1):
        w = sm * quota + min(sm, rem)
        r = next((i for i, p in enumerate(prefix) if p > w), len(counts))
        rows.append((r, w - (prefix[r - 1] if r else 0)) if r < len(counts) else (len(counts), 0))
    return rows


build_rubin_die_logits_plan = BuildRubinDieLogitsPlan()
