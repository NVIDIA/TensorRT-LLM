# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Separate-draft-KV policy follows the DFlash backend's storage ownership.

TRTLLM borrows the managed paged pool. VANILLA and FA4 own private context
buffers and must not allocate a redundant manager or be gated on its capacity.
"""

from types import SimpleNamespace
from typing import Optional

import pytest

from tensorrt_llm._torch.speculative.interface import should_use_separate_draft_kv_cache
from tensorrt_llm.llmapi import DFlashDecodingConfig, EagleDecodingConfig

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("backend", "uses_managed_pool"),
    [("VANILLA", False), ("FA4", False), ("TRTLLM", True)],
)
def test_dflash_draft_cache_matches_backend_storage(backend: str, uses_managed_pool: bool) -> None:
    config = DFlashDecodingConfig(max_draft_len=7, attention_backend=backend)
    assert config.spec_dec_mode.use_one_engine()
    assert not config._use_shared_kv_cache
    assert config._allow_separate_draft_kv_cache
    assert should_use_separate_draft_kv_cache(config) is uses_managed_pool


def test_default_dflash_has_no_redundant_mirror_or_target_draft_layers() -> None:
    from tensorrt_llm._torch.speculative.utils import get_num_spec_layers

    config = DFlashDecodingConfig(max_draft_len=7)
    assert config.attention_backend == "VANILLA"
    assert should_use_separate_draft_kv_cache(config) is False
    assert get_num_spec_layers(config) == 0


@pytest.mark.parametrize("backend", ["VANILLA", "FA4", "TRTLLM"])
def test_dflash_explicit_cache_opt_out_is_preserved(backend: str) -> None:
    config = DFlashDecodingConfig(max_draft_len=7, attention_backend=backend)
    config._allow_separate_draft_kv_cache = False
    assert should_use_separate_draft_kv_cache(config) is False


def test_eagle3_one_model_still_gets_a_separate_draft_kv_cache():
    """The DFlash exemption must not leak into other one-engine drafters."""
    config = EagleDecodingConfig(max_draft_len=3, speculative_model="/tmp/eagle3-draft")
    assert config.spec_dec_mode.is_eagle3_one_model()
    assert should_use_separate_draft_kv_cache(config) is True


@pytest.mark.parametrize(
    ("bound_to_pool", "reuse_addressable", "reads_rebased_view", "cur", "first_pos", "expected"),
    [
        # Managed pool: the block table is indexed by target position, so a
        # tail that reuse let the target start at first_pos is stored there.
        (True, False, True, 0, 8192, 8192),
        (True, True, True, 0, 8192, 8192),
        # A pool paired with the target's reuse holds the prefix below the
        # tail, so the tail goes on top of it even for a worker that reads
        # from position 0 (the Kimi K3 workers).
        (True, True, False, 0, 8192, 8192),
        # An unpaired pool read from position 0 numbers the tail from 0.
        (True, False, False, 0, 8192, 0),
        # A continuing chunk keeps the slot's stored length.
        (True, False, True, 4096, 4096, 4096),
        # Private arena: every request numbers from 0.
        (False, False, True, 0, 8192, 0),
        (False, False, True, 0, 0, 0),
    ],
)
def test_dflash_ctx_store_start_follows_the_pool_numbering(
    bound_to_pool: bool,
    reuse_addressable: bool,
    reads_rebased_view: bool,
    cur: int,
    first_pos: int,
    expected: int,
) -> None:
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_block_tables = object() if bound_to_pool else None
    worker._ctx_reuse_addressable = reuse_addressable
    worker._ctx_reads_rebased_view = reads_rebased_view
    assert worker._ctx_store_start(cur, first_pos) == expected


@pytest.mark.parametrize(
    ("cur", "first_pos", "expected"),
    [(0, 8192, None), (0, 65, None), (0, 64, 0), (0, 0, 0), (4096, 4096, 4096)],
)
def test_slot_from_zero_cannot_store_a_chunk_past_the_trail_on_a_windowed_pool(
    cur: int, first_pos: int, expected: Optional[int]
) -> None:
    """A worker that numbers slots from 0 (the Kimi K3 workers) on an unpaired
    sliding-window pool with a 64-token trail has no store start for a chunk
    whose slot starts more than the trail past 0: the manager releases the
    pages that slot would address. Within the trail every entry stays on a page
    it holds."""
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_block_tables = object()
    worker._ctx_reuse_addressable = False
    worker._ctx_reads_rebased_view = False
    worker._ctx_pool_windowed = True
    worker._ctx_pool_trail = 64
    assert worker._ctx_store_start(cur, first_pos) == expected


@pytest.mark.parametrize(
    "first_pos, capacity, warning",
    [(8192, 1 << 17, "skipping its context store"), (0, 3, "drafts nothing")],
    ids=["past_trail", "overflow"],
)
def test_skipped_context_store_releases_managed_slot(
    monkeypatch: pytest.MonkeyPatch, first_pos: int, capacity: int, warning: str
) -> None:
    """A skipped chunk releases just that request's slot and managed binding."""
    import collections

    import torch

    from tensorrt_llm._torch.speculative import dflash
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_block_tables = object()
    worker._ctx_kv_manager = None
    worker._managed_cache_bindings = {7: object(), 9: object()}
    worker._ctx_block_counts = torch.tensor([300])
    worker._ctx_page_size = 64
    worker._max_ctx = capacity
    worker._ctx_reuse_addressable = False
    worker._ctx_reads_rebased_view = False
    worker._ctx_pool_windowed = True
    worker._ctx_pool_trail = 64
    worker._req_ctx_pos = {}
    worker._req_to_slot = {}
    worker._free_slots = collections.deque([2])
    worker._ctx_len_host = [0, 0, 0]
    worker._ctx_base_host = [0, 0, 0]
    worker._ctx_len = torch.zeros(3, dtype=torch.long)
    worker._ctx_base_pages = torch.zeros(3, dtype=torch.long)
    worker._ctx_paged = False
    warnings = []
    monkeypatch.setattr(dflash.logger, "warning", warnings.append)

    slen = 4
    draft_model = SimpleNamespace(
        fc=object(), hidden_norm=object(), project_target_hidden=lambda hs: hs
    )
    spec_metadata = SimpleNamespace(
        get_hidden_states=lambda n: torch.zeros(n, 8),
        host_position_ids=torch.arange(first_pos, first_pos + slen),
        request_ids=[7],
    )
    attn_metadata = SimpleNamespace(
        num_ctx_tokens=slen, num_contexts=1, _seq_lens=torch.tensor([slen])
    )
    worker._store_prefill_context(
        draft_model,
        spec_metadata,
        attn_metadata,
        torch.arange(first_pos, first_pos + slen),
        slen,
    )

    assert 7 not in worker._req_to_slot and 7 not in worker._req_ctx_pos
    assert set(worker._managed_cache_bindings) == {9}
    assert list(worker._free_slots) == [2]
    assert worker._ctx_len_host[2] == 0 and worker._ctx_len.tolist()[2] == 0
    assert len(warnings) == 1
    assert warning in warnings[0]


@pytest.mark.parametrize(
    ("cur", "start", "reuse_addressable", "expected"),
    [
        # Unpaired pool, tail stored at a reused prefix's end: the pages below
        # it hold no drafter K/V and are hidden from the block decode.
        (0, 8192, False, 128),
        # A start inside a page rounds the base up; the tail tokens in that
        # page stay stored but unread.
        (0, 8200, False, 129),
        # A continuing chunk numbers from the stored length: no base change.
        (4096, 4096, False, None),
        # A pool paired with the target's reuse holds the prefix's drafter K/V.
        (0, 8192, True, None),
    ],
)
def test_dflash_ctx_base_for_store(
    cur: int, start: int, reuse_addressable: bool, expected: int | None
) -> None:
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_page_size = 64
    worker._ctx_reuse_addressable = reuse_addressable
    assert worker._ctx_base_for_store(cur, start) == expected


def test_dflash_rebased_ctx_rows_hide_the_reused_prefix() -> None:
    """A tail stored after a reused prefix on an unpaired pool. The block decode
    reads the slot's row rebased to the tail and a context length shortened by
    the prefix, so the never-written prefix pages (poisoned here) are not within
    reach, and every tail position still resolves to the page and offset the
    store wrote it to."""
    import torch

    from tensorrt_llm._torch.speculative.dflash import dflash_rebased_ctx_rows

    page_size, first_pos, tail = 4, 24, 5
    row = torch.tensor([[7, 3, 11, 0, 5, 9, 13, 2, 6, 1, 15, 4, 8, 10, 12, 14]], dtype=torch.int32)
    pool = torch.zeros(16, page_size)
    pool[row[0, : first_pos // page_size].long()] = float("nan")
    for pos in range(first_pos, first_pos + tail):
        pool[row[0, pos // page_size], pos % page_size] = pos

    base_pages = torch.tensor([first_pos // page_size])
    view = dflash_rebased_ctx_rows(row, base_pages)
    num_ctx = first_pos + tail - base_pages.item() * page_size
    assert view.shape == row.shape
    readable = view[0, : -(-num_ctx // page_size)].long()
    assert torch.isfinite(pool[readable]).all()
    for pos in range(num_ctx):
        assert pool[view[0, pos // page_size], pos % page_size] == first_pos + pos
    # A slot without a base reads its row unchanged.
    assert torch.equal(dflash_rebased_ctx_rows(row, torch.zeros(1, dtype=torch.long)), row)


@pytest.mark.parametrize(
    ("first_pos", "tail"),
    [
        # A reused prefix ending inside a 64-token page with a one-token tail:
        # the base rounds up to the next page and the context stays shorter
        # than it for 55 steps.
        (8200, 1),
        # One token into a page: the first write offsets overlap the stored
        # tail, which sits below the base and is never read.
        (8193, 1),
        # A page-aligned prefix end is never short of its base.
        (8192, 1),
    ],
)
def test_dflash_rebased_ctx_view_writes_the_block_into_an_owned_page(
    first_pos: int, tail: int
) -> None:
    """A tail stored after a reused prefix on an unpaired pool, with the mirror
    funded the way the manager funds it: pages up to the one holding the
    context plus the draft tokens, the window below it, nothing past it. The
    block decode writes the block's own K/V at rebased positions
    num_ctx .. num_ctx + block_size through the view it reads, so at every
    context length those positions must resolve to a funded entry, including
    the steps on which the context is still shorter than the rounded-up base
    and the decode reads nothing. Entry ``base`` is unfunded on those steps and
    holds 0, the pool page another request owns."""
    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashWorker, dflash_rebased_ctx_view

    page_size, block_size, draft_len, window_pages = 64, 3, 3, 64
    worker = object.__new__(DFlashWorker)
    worker._ctx_page_size = page_size
    worker._ctx_reuse_addressable = False
    base = worker._ctx_base_for_store(0, first_pos)
    assert base == -(-first_pos // page_size)
    base_pages = torch.tensor([base])

    def funded_row(ctx_len: int) -> torch.Tensor:
        last = (ctx_len + draft_len - 1) // page_size
        row = torch.zeros(1, base + 8, dtype=torch.int32)
        row[0, last + 1 - window_pages : last + 1] = (
            torch.arange(last + 1 - window_pages, last + 1, dtype=torch.int32) + 1000
        )
        return row

    blind_steps = 0
    for ctx_len in range(first_pos + tail, (base + 1) * page_size):
        row = funded_row(ctx_len)
        view, num_ctx = dflash_rebased_ctx_view(row, base_pages, torch.tensor([ctx_len]), page_size)
        assert view.shape == row.shape
        blind = ctx_len < base * page_size
        blind_steps += blind
        assert num_ctx.item() == max(0, ctx_len - base * page_size)
        if blind:
            assert view[0, 0] == row[0, ctx_len // page_size]
            if (ctx_len + draft_len - 1) // page_size < base:
                # Entry ``base`` is funded only once the draft tokens reach it.
                assert row[0, base] == 0
        for pos in range(num_ctx.item() + block_size):
            entry = view[0, pos // page_size]
            assert entry >= 1000, (ctx_len, pos)
            if pos < num_ctx.item():
                # A read position p is absolute position base * page_size + p.
                assert entry == row[0, (base * page_size + pos) // page_size]
    assert blind_steps == max(0, base * page_size - first_pos - tail)


def test_dflash_write_ctx_len_zero_length_reset_wins_over_a_pending_base() -> None:
    """_store_prefill_context records a chunk's base pages before the overflow
    check that may reset the same slot to length 0 in the same call. The reset
    takes precedence: the slot ends with length 0 and base 0 on the host
    mirrors and the device tensors alike, while a slot that was not reset keeps
    its new length and base."""
    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_len_host = [0, 512, 64]
    worker._ctx_base_host = [0, 8, 1]
    worker._ctx_len = torch.tensor(worker._ctx_len_host)
    worker._ctx_base_pages = torch.tensor(worker._ctx_base_host)

    # Slot 1: base recorded, then reset by the overflow check. Slot 2: a
    # continuing chunk with a new base.
    worker._write_ctx_len({1: 0, 2: 96}, {1: 128, 2: 2})

    assert worker._ctx_len_host == [0, 0, 96]
    assert worker._ctx_base_host == [0, 0, 2]
    assert worker._ctx_len.tolist() == [0, 0, 96]
    assert worker._ctx_base_pages.tolist() == [0, 0, 2]


@pytest.mark.parametrize(
    ("bound_to_pool", "unified", "page_aligned", "reuse_addressable", "position", "expected"),
    [
        # A disaggregated generation row: the slot starts empty at the first
        # position of the page holding its position and reads from there,
        # paired with reuse or not (the mirror of such a request never looked
        # a prefix up).
        (True, False, True, False, 8200, (8192, 128)),
        (True, False, True, True, 8200, (8192, 128)),
        (True, False, True, False, 8192, (8192, 128)),
        # Clamped to the drafter's context ceiling, base included.
        (True, False, True, False, 1 << 20, (65536, 1024)),
        # A pool window shorter than a page may already have released that
        # page: the slot starts at the position, reading from the next page.
        (True, False, False, False, 8200, (8200, 129)),
        # A unified manager holds the drafter K/V below the position (the
        # draft layers travel with the target's prompt KV): the slot starts at
        # the position and reads from base 0, clamped like any other.
        (True, True, True, True, 8200, (8200, 0)),
        (True, True, True, True, 1 << 20, (65536, 0)),
        # The private arena is slot-addressed and starts at 0.
        (False, False, True, False, 8200, (0, None)),
    ],
)
def test_dflash_generation_slot_seed_is_absolute_with_a_base(
    bound_to_pool: bool,
    unified: bool,
    page_aligned: bool,
    reuse_addressable: bool,
    position: int,
    expected: tuple,
) -> None:
    """A generation row that gets a fresh slot (a disaggregated generation
    worker's first step, or a request whose slot was evicted) starts in the
    coordinates of its draft mirror, at a page boundary no further than a page
    below its absolute position, with every page below the base hidden from
    the block decode -- or, on a unified manager, at the position itself with
    nothing hidden."""
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_block_tables = object() if bound_to_pool else None
    worker._ctx_unified_cache = unified
    worker._ctx_reuse_addressable = reuse_addressable
    worker._ctx_seed_page_aligned = page_aligned
    worker._ctx_page_size = 64
    worker._max_ctx = 65536
    updates, bases = {}, {}
    worker._seed_generation_slot(3, position, updates, bases)
    assert (updates[3], bases.get(3)) == expected


def test_dflash_assign_slot_resets_the_base_of_a_reused_slot() -> None:
    """A slot freed and handed out again inside one batched update starts
    with base 0, not the previous occupant's base."""
    from collections import deque

    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._req_to_slot = {7: 0}
    worker._free_slots = deque()
    updates, bases = {}, {}
    assert worker._assign_slot(8, reset=True, updates=updates, bases=bases) is None
    assert worker._assign_slot(7, reset=True, updates=updates, bases=bases) == 0
    assert (updates, bases) == ({0: 0}, {0: 0})


def test_dflash_rollback_restores_the_base_pages() -> None:
    """A failed or warmup forward rolls the slot lengths back to the
    pre-forward snapshot, and the base pages with them, on the device and the
    host mirror; a base seeded during the forward does not survive."""
    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._ctx_len_host = [0, 512, 64]
    worker._ctx_base_host = [0, 8, 0]
    worker._ctx_len = torch.tensor(worker._ctx_len_host)
    worker._ctx_base_pages = torch.tensor(worker._ctx_base_host)
    worker._req_ctx_pos = {}
    worker._saved_ctx_len = worker._ctx_len.clone()
    worker._saved_ctx_len_host = list(worker._ctx_len_host)
    worker._saved_ctx_base = worker._ctx_base_pages.clone()
    worker._saved_ctx_base_host = list(worker._ctx_base_host)
    worker._saved_req_ctx_pos = {}

    worker._write_ctx_len({1: 0, 2: 8200}, {2: 129})
    worker._restore_ctx_len_device()
    worker._restore_ctx_len_host()

    assert worker._ctx_len.tolist() == [0, 512, 64]
    assert worker._ctx_base_pages.tolist() == [0, 8, 0]
    assert worker._ctx_len_host == [0, 512, 64]
    assert worker._ctx_base_host == [0, 8, 0]


@pytest.mark.parametrize(
    ("windows", "expected"),
    [
        (None, True),
        ([None, None], True),
        ([None, 4096], True),
        ([128, 4096], True),
        ([None, 64], False),
    ],
)
def test_dflash_windows_span_a_page(windows: list | None, expected: bool) -> None:
    """A full-attention layer (window None) keeps every page; only a window
    shorter than a page rules out the page-aligned generation seed."""
    from tensorrt_llm._torch.speculative.dflash import dflash_windows_span_a_page

    assert dflash_windows_span_a_page(windows, 128) is expected


def test_warmup_reseeds_generation_slots_from_the_batch_positions() -> None:
    """CUDA-graph warmup reuses dummy request ids across batches. A generation
    row's slot that kept a longer batch's length is seeded from this batch's
    position (capped at the context capacity); context rows, rows without a
    slot and the attention-DP dummy keep their slots as they are."""
    import torch

    from tensorrt_llm._torch.pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = object.__new__(DFlashWorker)
    worker._max_ctx = 1000
    worker._req_to_slot = {5: 3, 7: 0, 8: 1, ATTENTION_DP_DUMMY_REQUEST_ID: 2}
    worker._ctx_len = torch.tensor([900, 900, 900, 900, 0])
    worker._ctx_len_host = [900, 900, 900, 900, 0]
    worker._ctx_base_pages = torch.zeros(5, dtype=torch.long)
    worker._ctx_base_host = [0] * 5
    spec_metadata = SimpleNamespace(
        request_ids=[5, 7, 8, ATTENTION_DP_DUMMY_REQUEST_ID, 9],
        num_generations=4,
        seq_lens=[3, 2, 2, 2, 2],
        host_position_ids=torch.tensor([0, 1, 2, 40, 41, 2000, 2001, 10, 11, 60, 61]),
    )
    worker._reseed_warmup_generation_slots(spec_metadata)
    assert worker._ctx_len.tolist() == [40, 1000, 900, 900, 0]
    assert worker._ctx_len_host == [40, 1000, 900, 900, 0]


@pytest.mark.parametrize(
    ("is_cuda_graph", "is_warmup", "unified", "reseeded"),
    [
        (True, True, True, True),
        (True, False, True, False),
        (False, True, True, False),
        (True, True, False, False),
    ],
)
def test_prepare_reseeds_the_slots_of_a_cuda_graph_warmup_batch(
    is_cuda_graph: bool, is_warmup: bool, unified: bool, reseeded: bool
) -> None:
    """prepare() reseeds a unified cache's generation slots for a CUDA-graph
    warmup batch, before any forward: a capture that runs no eager forward
    first, and the replay after it, then read this batch's lengths. A serving
    step keeps the lengths its replays advanced."""
    from collections import deque

    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, DFlashWorker

    class _Buffer:
        values = None

        def update(self, values: torch.Tensor) -> None:
            self.values = values.tolist()

    worker = object.__new__(DFlashWorker)
    worker._ctx_buf_inited = True
    worker._ctx_unified_cache = unified
    worker._max_ctx = 1000
    worker._req_to_slot = {7: 0, 8: 1}
    worker._req_ctx_pos = {}
    worker._free_slots = deque([2])
    worker._graph_dummy_id_floor = 1 << 62
    worker._dummy_slot = 3
    worker._batch_to_slot_buffer = _Buffer()
    worker._ctx_len = torch.tensor([900, 900, 0, 0])
    worker._ctx_len_host = [900, 900, 0, 0]
    worker._ctx_base_pages = torch.zeros(4, dtype=torch.long)
    worker._ctx_base_host = [0] * 4

    metadata = object.__new__(DFlashSpecMetadata)
    metadata._batch_indices_buffer = _Buffer()
    setattr(metadata, "_dflash_worker", worker)
    metadata.request_ids = [7, 8]
    metadata.num_generations = 2
    metadata.seq_lens = [2, 2]
    metadata.host_position_ids = torch.tensor([40, 41, 60, 61])
    metadata.is_cuda_graph = is_cuda_graph
    metadata.is_warmup = is_warmup
    metadata.prepare()

    expected = [40, 60, 0, 0] if reseeded else [900, 900, 0, 0]
    assert worker._ctx_len.tolist() == expected
    assert worker._ctx_len_host == expected
    assert worker._batch_to_slot_buffer.values == [0, 1]


@pytest.mark.parametrize(
    ("addressable", "joins_reuse", "helix", "raises", "warns"),
    [
        (True, True, True, False, False),
        (False, False, True, False, False),
        (False, True, False, False, True),
        (False, True, True, True, False),
    ],
    ids=["addressable", "unpaired", "paired_no_helix_warns", "paired_helix_raises"],
)
def test_dflash_unreachable_reused_prefix_raises_under_helix(
    addressable: bool,
    joins_reuse: bool,
    helix: bool,
    raises: bool,
    warns: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paired draft pool whose prefixes the drafter cannot read loses only
    acceptance length: helix context parallelism refuses it, others warn. The
    worker sees the mapping repurpose_helix_cp_to_tp() returns, whose cp_size is 1."""
    from tensorrt_llm._torch.speculative import dflash
    from tensorrt_llm._torch.speculative.dspark import DSparkWorker
    from tensorrt_llm.mapping import CpType, Mapping

    worker = object.__new__(DSparkWorker)
    worker._ctx_reuse_addressable = addressable
    worker._dflash_attention_backend = "TRTLLM"
    worker.mapping = (
        Mapping(
            world_size=8, rank=0, tp_size=4, cp_size=2, cp_config={"cp_type": CpType.HELIX}
        ).repurpose_helix_cp_to_tp()
        if helix
        else Mapping()
    )
    warnings = []
    monkeypatch.setattr(dflash.logger, "warning", warnings.append)
    if raises:
        with pytest.raises(ValueError, match="DSparkWorker: .*Helix context parallelism"):
            worker._check_ctx_reuse_addressable(joins_reuse)
    else:
        worker._check_ctx_reuse_addressable(joins_reuse)
    assert bool(warnings) == warns


def test_dflash_batched_slot_writes_match_the_default_writes(monkeypatch) -> None:
    """With enable_batch_slot_writes, one upload per call leaves the device buffers and the host mirrors exactly as
    the default per-buffer uploads do after every call: two different length and base maps, a base-only update, and
    a zero-length reset that wins over a conflicting base for the same slot."""
    import torch

    from tensorrt_llm._torch.speculative import dflash as dflash_module
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    monkeypatch.setattr(dflash_module, "prefer_pinned", lambda: False)
    calls = [
        ({1: 64, 3: 512}, {1: 2, 2: 7}),
        ({}, {3: 4}),
        ({2: 0, 4: 96}, {2: 128, 4: 3}),
    ]
    # (lengths, bases) after each call.
    expected = [
        ([0, 64, 64, 512, 0], [0, 2, 7, 0, 5]),
        ([0, 64, 64, 512, 0], [0, 2, 7, 4, 5]),
        ([0, 64, 0, 512, 96], [0, 2, 0, 4, 3]),
    ]
    workers = []
    for batched in (False, True):
        worker = object.__new__(DFlashWorker)
        worker._ctx_len_host = [0, 512, 64, 8, 0]
        worker._ctx_base_host = [0, 8, 1, 0, 5]
        worker._ctx_len = torch.tensor(worker._ctx_len_host)
        worker._ctx_base_pages = torch.tensor(worker._ctx_base_host)
        if batched:
            assert worker.enable_batch_slot_writes() is True
        workers.append(worker)

    default, batched = workers
    for (updates, bases), (lengths, base_pages) in zip(calls, expected):
        for worker in workers:
            worker._write_ctx_len(updates, bases)
        assert batched._ctx_len_host == default._ctx_len_host == lengths
        assert batched._ctx_base_host == default._ctx_base_host == base_pages
        assert batched._ctx_len.tolist() == default._ctx_len.tolist() == lengths
        assert batched._ctx_base_pages.tolist() == default._ctx_base_pages.tolist() == base_pages


def test_dflash_kv_for_an_fp8_pool_saturates_instead_of_overflowing() -> None:
    """dflash_kv_for_pool: identity for the pool's own dtype, a saturating cast for an FP8 E4M3 pool (no NaN past
    its finite range) and a plain cast for any other dtype; the input is left as it was."""
    import torch

    from tensorrt_llm._torch.speculative.dflash_attention import dflash_kv_for_pool

    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    x = torch.tensor([0.5, -3.0, 448.0, 1000.0, -1e6], dtype=torch.bfloat16)
    before = x.clone()

    assert dflash_kv_for_pool(x, torch.bfloat16) is x

    stored = dflash_kv_for_pool(x, torch.float8_e4m3fn)
    assert stored.dtype == torch.float8_e4m3fn
    assert stored.float().tolist() == [0.5, -3.0, fp8_max, fp8_max, -fp8_max]
    assert torch.equal(x, before)

    widened = dflash_kv_for_pool(x, torch.float32)
    assert widened.dtype == torch.float32 and torch.equal(widened, x.float())


def test_dflash_failed_forward_rolls_the_context_back_when_the_model_rewind_raises() -> None:
    """A model's kv_lens rewind (SpecTail) that raises during a failed forward's cleanup still lets the worker roll
    its context lengths back to the pre-forward snapshot."""
    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    def rewind(worker, attn_metadata, spec_metadata):
        raise RuntimeError("rewind failed")

    worker = object.__new__(DFlashWorker)
    worker._spec_tail = SimpleNamespace(apply_kv_rewind_after_draft=rewind)
    worker._kv_rewind_pending = True
    worker._ctx_len_restore_pending = True
    worker._ctx_len = torch.tensor([5, 6])
    worker._saved_ctx_len = torch.tensor([1, 2])
    worker._saved_ctx_base = None
    worker._ctx_len_host = [5, 6]
    worker._saved_ctx_len_host = [1, 2]
    worker._saved_ctx_base_host = None
    worker._saved_req_ctx_pos = None
    attn_metadata = SimpleNamespace(has_spec_dec_saved_state=False)

    with pytest.raises(RuntimeError, match="rewind failed"):
        worker._ensure_spec_dec_state_restored(attn_metadata, SimpleNamespace())

    assert worker._ctx_len.tolist() == [1, 2] and worker._ctx_len_host == [1, 2]
    assert worker._ctx_len_restore_pending is False


def test_dflash_stock_context_store_appends_saturated_fp8_k_and_v() -> None:
    """On an FP8 E4M3 draft pool the worker's stock context store hands each layer's K and V to that layer's paged
    append converted to the pool dtype, saturated at its finite range."""
    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    appended = []
    num_layers = 2
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    worker = object.__new__(DFlashWorker)
    worker._ctx_kv_converts = True
    worker._ctx_kv_buf = [
        torch.zeros(2, 2, 1, 4, 2, dtype=torch.float8_e4m3fn) for _ in range(num_layers)
    ]
    worker._ctx_paged_append = lambda **kwargs: appended.append(kwargs)
    worker._ctx_block_tables = torch.zeros(1, 2, dtype=torch.int32)
    worker._ctx_block_indptr = torch.tensor([0, 2], dtype=torch.int32)
    worker._ctx_kv_last_page_len = torch.ones(1, dtype=torch.int32)
    # [tokens, layers, kv heads, head dim]: different values per layer, one past the E4M3 range in each of K and V.
    k = torch.tensor([[[[1.0, 1000.0]], [[3.0, -2000.0]]]], dtype=torch.bfloat16)
    v = torch.tensor([[[[-1000.0, 2.0]], [[4.0, 500.0]]]], dtype=torch.bfloat16)
    expected = [
        ([[[1.0, fp8_max]]], [[[-fp8_max, 2.0]]]),
        ([[[3.0, -fp8_max]]], [[[4.0, fp8_max]]]),
    ]

    worker._store_context_kv_paged(k, v, torch.zeros(1), torch.zeros(1))

    assert len(appended) == num_layers
    for layer_idx, (call, (key, value)) in enumerate(zip(appended, expected)):
        assert call["paged_kv_cache"] is worker._ctx_kv_buf[layer_idx]
        assert call["append_key"].dtype == call["append_value"].dtype == torch.float8_e4m3fn
        assert call["append_key"].float().tolist() == key
        assert call["append_value"].float().tolist() == value
