# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Byte-level replay of the writes that the senders of one request build.

Each case builds the sender and receiver page tables of a placement, runs the real
``Sender._build_kv_write_meta`` of every sender that the receiver connects to, and applies the
writes to simulated pools. One pool cell stands for one byte and holds a code of
(role, global head, global token, byte), so a misplaced head, page or token fails the check.
"""

import itertools
import math
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import TokenRange
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import KVSendTask, RecvReqInfo, Sender
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    CacheKind,
    KVCachePageTable,
    LocalLayer,
    MambaLayerGroup,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.placement import (
    ATTENTION_PLACEMENT,
    DKV_PLACEMENT,
    HEAD_SHARDED_PLACEMENT,
    REPLICATED_PLACEMENT,
    Placement,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2, _chunk_bytes
from tensorrt_llm.disaggregated_params import DisaggregatedParams

pytestmark = pytest.mark.cpu_only

TOKENS_PER_PAGE = 4
BYTES_PER_HEAD_TOKEN = 2
_POOL_STRIDE = 1 << 24


@dataclass
class Rank:
    """One rank of a simulated worker: its RankInfo and the cells of its one pool."""

    info: RankInfo
    cells: np.ndarray
    writes: np.ndarray

    @property
    def table(self) -> KVCachePageTable:
        return self.info.page_table

    @property
    def base(self) -> int:
        return self.table.pool_groups[0].pools[0].base_address


def _rank_info(
    name,
    *,
    tp,
    tp_rank,
    cp=1,
    cp_rank=0,
    adp=False,
    mla=False,
    heads=1,
    tokens_per_page=TOKENS_PER_PAGE,
):
    return RankInfo(
        instance_name=name,
        instance_rank=tp_rank * cp + cp_rank,
        tp_size=tp,
        tp_rank=tp_rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        cp_size=cp,
        cp_rank=cp_rank,
        dp_size=tp if adp else 1,
        dp_rank=tp_rank if adp else 0,
        attention=AttentionInfo(heads, tokens_per_page, BYTES_PER_HEAD_TOKEN, 1, adp, mla),
    )


def _paged_rank(
    info: RankInfo,
    placement: Placement,
    *,
    roles,
    heads: int,
    num_slots: int,
    pool_id: int,
    pages_per_entry: int = 1,
) -> Rank:
    """Give ``info`` one paged layer whose buffers are ``[heads, entry tokens, bytes]`` planes.

    A ledger block spans the pages of every rank that deals pages, and an entry that deals no
    pages keeps ``pages_per_entry`` of them.
    """
    ledger_pages = placement.pages(info.topology).count * pages_per_entry
    entry_tokens = pages_per_entry * TOKENS_PER_PAGE
    buffer = heads * entry_tokens * BYTES_PER_HEAD_TOKEN
    view = PoolView(
        pool_idx=0,
        buffer_entries=np.array(
            [(0, i * buffer, buffer) for i in range(len(roles))], dtype=BUFFER_ENTRY_DTYPE
        ),
        pool_role=frozenset(roles),
        mapper_kind=MapperKind.HND,
        bytes_per_layer=len(roles) * buffer,
        num_kv_heads=heads,
    )
    group = AttentionLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(0, 0)],
        pool_views=[view],
        kv_head_num_per_rank=heads,
        placement=placement,
    )
    slot_bytes = len(roles) * buffer
    pool = PhysicalPool(
        base_address=(pool_id + 1) * _POOL_STRIDE, slot_bytes=slot_bytes, num_slots=num_slots
    )
    info.page_table = KVCachePageTable(
        tokens_per_block=ledger_pages * TOKENS_PER_PAGE,
        layer_groups=[group],
        pool_groups=[PhysicalPoolGroup(pools=[pool])],
    )
    size = slot_bytes * num_slots
    return Rank(info, np.full(size, -1, dtype=np.int64), np.zeros(size, dtype=np.int64))


def _code(role: int, head: int, token: int, byte: int) -> int:
    return ((role * 1000 + head) * 100000 + token) * 10 + byte


def _cells(rank: Rank, slot: int, role: int, head: int, page_in_entry: int):
    """Cell indices of one head's page inside a slot."""
    layout = rank.info.entry_layout(rank.table, 0)
    view = rank.table.layer_groups[0].pool_views[0]
    buffer = view.bytes_per_layer // len(view.pool_role)
    row = layout.pages_per_entry * TOKENS_PER_PAGE * BYTES_PER_HEAD_TOKEN
    start = (
        slot * rank.table.pool_groups[0].pools[0].slot_bytes
        + role * buffer
        + head * row
        + page_in_entry * TOKENS_PER_PAGE * BYTES_PER_HEAD_TOKEN
    )
    return start, start + TOKENS_PER_PAGE * BYTES_PER_HEAD_TOKEN


def _page_codes(role: int, head: int, page: int) -> np.ndarray:
    tokens = page * TOKENS_PER_PAGE + np.arange(TOKENS_PER_PAGE)
    return np.array([_code(role, head, t, b) for t in tokens for b in range(BYTES_PER_HEAD_TOKEN)])


def _held(rank: Rank, table: np.ndarray, num_pages: int):
    """Yield (slot, page within entry, global page) for the pages the table holds."""
    layout = rank.info.entry_layout(rank.table, 0)
    for entry, slot in enumerate(table):
        if slot < 0:
            continue
        for offset in range(layout.pages_per_entry):
            page = int(layout.global_pages(np.array([entry]), np.array([offset]))[0])
            if page < num_pages:
                yield int(slot), offset, page


def _table(rank: Rank, num_pages: int, *, cached_entries: int = 0) -> np.ndarray:
    layout = rank.info.entry_layout(rank.table, 0)
    entries = layout.num_entries(num_pages)
    num_slots = rank.table.pool_groups[0].pools[0].num_slots
    table = num_slots - 1 - np.arange(entries)  # a permutation: slot order is not entry order
    table[:cached_entries] = -1
    return table


def _real_head(head_shard, local_head: int, heads: int, total_heads: int) -> int:
    """The model head that a rank keeps, with contiguous duplication when ranks outnumber heads."""
    virtual = head_shard.index * heads + local_head
    return virtual * total_heads // (head_shard.count * heads)


def _fill(rank: Rank, table: np.ndarray, num_pages: int, roles: int, heads: int, total: int):
    shard = rank.info.placement(rank.table.layer_groups[0]).heads(rank.info.topology)
    for slot, offset, page in _held(rank, table, num_pages):
        for role, head in itertools.product(range(roles), range(heads)):
            start, end = _cells(rank, slot, role, head, offset)
            rank.cells[start:end] = _page_codes(role, _real_head(shard, head, heads, total), page)


def _whole_prompt(num_pages: int):
    return [(0, num_pages)]


def _pieces(num_pages: int, size: int):
    """Page ranges of a pipelined transfer that sends ``size`` pages at a time."""
    return [(start, min(start + size, num_pages)) for start in range(0, num_pages, size)]


def _replay(
    senders: list[Rank], receiver: Rank, src_tables, dst_table, prompt_len: int, pieces=None
):
    """Apply the writes of every sender that the receiver connects to, piece by piece.

    A piece sends the entries that it completes, as ``_build_prefill_extent`` selects them.
    """
    num_pages = -(-prompt_len // TOKENS_PER_PAGE)
    pieces = pieces or _whole_prompt(num_pages)
    pools = {rank.base: rank for rank in senders + [receiver]}
    receiver_registrar = PeerRegistrar(receiver.info, KVRegionExtractorV1(receiver.table))
    receiver_registrar.validate_peer(senders[0].info, as_sender=False)
    # The receiver connects to the sender DP group that serves the request.
    connected = receiver_registrar.get_peer_overlap(senders[0].info, senders[0].info.dp_rank).ranks
    for sender in senders:
        if sender.info.instance_rank not in connected:
            continue
        registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
        registrar.register(receiver.info.instance_name, receiver.info.instance_rank, receiver.info)
        node = object.__new__(Sender)
        node._shutdown = True
        node._sessions_lock = threading.Lock()
        node._registrar = registrar
        table = src_tables[sender.info.instance_rank]
        layout = sender.info.entry_layout(sender.table, 0)
        for start_page, end_page in pieces:
            is_last = end_page == num_pages
            entries = layout.entries_completed(start_page, end_page, num_pages)
            piece_table = np.full_like(table, -1)
            piece_table[entries] = table[entries]
            end_token = prompt_len if is_last else end_page * TOKENS_PER_PAGE
            chunk = Chunk(
                [piece_table],
                [CacheKind.PAGED],
                TokenRange(start_page * TOKENS_PER_PAGE, end_token),
                is_last,
            )
            task = KVSendTask(chunk, DisaggregatedParams(disagg_request_id=7), 0, prompt_len)
            request = RecvReqInfo(
                1, receiver.info.instance_name, receiver.info.instance_rank, [dst_table], 7
            )
            meta = node._build_kv_write_meta(task, request)
            for src, dst, size in zip(meta.src_ptrs, meta.dst_ptrs, meta.sizes, strict=True):
                source = pools[int(src) // _POOL_STRIDE * _POOL_STRIDE]
                assert source in senders
                src_off, dst_off = int(src) - source.base, int(dst) - receiver.base
                receiver.cells[dst_off : dst_off + size] = source.cells[src_off : src_off + size]
                receiver.writes[dst_off : dst_off + size] += 1


def _check(receiver: Rank, dst_table, num_pages: int, roles: int, heads: int, total: int):
    shard = receiver.info.placement(receiver.table.layer_groups[0]).heads(receiver.info.topology)
    expected_writes = np.zeros_like(receiver.writes)
    for slot, offset, page in _held(receiver, dst_table, num_pages):
        for role, head in itertools.product(range(roles), range(heads)):
            start, end = _cells(receiver, slot, role, head, offset)
            expected = _page_codes(role, _real_head(shard, head, heads, total), page)
            np.testing.assert_array_equal(
                receiver.cells[start:end], expected, err_msg=f"page {page} head {head}"
            )
            expected_writes[start:end] = 1
    np.testing.assert_array_equal(receiver.writes, expected_writes)


def _expected_bytes(receiver: Rank, dst_table, prompt_len: int):
    """``_chunk_bytes`` of the receiver's whole-prompt chunk."""
    chunk = Chunk([dst_table], [CacheKind.PAGED], TokenRange(0, prompt_len), True)
    return _chunk_bytes(receiver.info, chunk)


def _receivers(kind: str, size: int):
    if kind == "attention-dp":
        # Two DP groups; the request is in DP group 1.
        return [_rank_info("gen", tp=2, tp_rank=1, adp=True, mla=True)]
    return [_rank_info("gen", tp=1, tp_rank=0, cp=size, cp_rank=h, mla=True) for h in range(size)]


@pytest.mark.parametrize("dkv", [2, 4, 8])
@pytest.mark.parametrize(
    "receiver_kind, helix",
    [("attention-dp", 1), ("helix", 1), ("helix", 2), ("helix", 4), ("helix", 8)],
)
def test_every_dkv_page_is_written_exactly_once(dkv, receiver_kind, helix):
    """MLA target pages from a DKV group reach attention-DP and Helix receivers once each.

    The receiver expects the bytes that the senders write (``_chunk_bytes``). Without a cached
    prefix, the request total of each receiver with pages is what all receivers get.
    """
    period = math.lcm(dkv, helix)
    for num_pages in range(1, 3 * period + 2):
        prompt_len = num_pages * TOKENS_PER_PAGE - (num_pages % 3)  # some final pages are partial
        cached_choices = (0, 1, 3) if receiver_kind == "attention-dp" else (0,)
        for cached in cached_choices:
            senders = [
                _paged_rank(
                    _rank_info("ctx", tp=dkv, tp_rank=r, mla=True),
                    DKV_PLACEMENT,
                    roles=("key",),
                    heads=1,
                    num_slots=3 * period + 2,
                    pool_id=r,
                )
                for r in range(dkv)
            ]
            src_tables = {s.info.instance_rank: _table(s, num_pages) for s in senders}
            for sender in senders:
                _fill(sender, src_tables[sender.info.instance_rank], num_pages, 1, 1, 1)
            written, request_totals = 0, set()
            for info in _receivers(receiver_kind, helix):
                receiver = _paged_rank(
                    info,
                    ATTENTION_PLACEMENT,
                    roles=("key",),
                    heads=1,
                    num_slots=3 * period + 2,
                    pool_id=100,
                )
                dst_table = _table(receiver, num_pages, cached_entries=min(cached, num_pages))
                _replay(senders, receiver, src_tables, dst_table, prompt_len)
                _check(receiver, dst_table, num_pages, 1, 1, 1)
                expected = _expected_bytes(receiver, dst_table, prompt_len)
                assert receiver.writes.sum() == expected.expected_write
                written += expected.expected_write
                if expected.expected_write:
                    # A CP rank without pages reports nothing; CP rank 0 holds page 0.
                    request_totals.add(expected.request_total)
            if cached == 0:
                assert request_totals == {written}


@pytest.mark.parametrize("dkv", [2, 4])
@pytest.mark.parametrize("piece_pages", [1, 2, 3])
def test_pipelined_dkv_pieces_write_every_page_once(dkv, piece_pages):
    """Pipelined pieces of a DKV prompt reach an attention-DP receiver once each."""
    for num_pages in range(1, 3 * dkv + 2):
        prompt_len = num_pages * TOKENS_PER_PAGE - (num_pages % 3)
        senders = [
            _paged_rank(
                _rank_info("ctx", tp=dkv, tp_rank=r, mla=True),
                DKV_PLACEMENT,
                roles=("key",),
                heads=1,
                num_slots=num_pages + 2,
                pool_id=r,
            )
            for r in range(dkv)
        ]
        src_tables = {s.info.instance_rank: _table(s, num_pages) for s in senders}
        for sender in senders:
            _fill(sender, src_tables[sender.info.instance_rank], num_pages, 1, 1, 1)
        receiver = _paged_rank(
            _receivers("attention-dp", 1)[0],
            ATTENTION_PLACEMENT,
            roles=("key",),
            heads=1,
            num_slots=num_pages + 2,
            pool_id=100,
        )
        dst_table = _table(receiver, num_pages)
        _replay(
            senders, receiver, src_tables, dst_table, prompt_len, _pieces(num_pages, piece_pages)
        )
        _check(receiver, dst_table, num_pages, 1, 1, 1)


_DRAFT_CASES = [
    # ctx TP2 without DKV keeps one page per entry; Helix CP2 keeps two pages per head row.
    ("tp2-helix2", ("tp", 2), ("helix", 2), 4),
    ("dkv2-adp", ("dkv", 2), ("attention-dp", 1), 4),
    ("dkv2-helix2", ("dkv", 2), ("helix", 2), 4),
    ("dkv8-helix4", ("dkv", 8), ("helix", 4), 16),
    # More ranks than draft heads: duplicated heads elect once.
    ("dkv4-helix2-duplicated", ("dkv", 4), ("helix", 2), 2),
]


@pytest.mark.parametrize(
    "ctx, gen, total_heads, piece_pages",
    [
        pytest.param(ctx, gen, heads, pieces, id=f"{name}-{pieces or 'whole'}")
        for name, ctx, gen, heads in _DRAFT_CASES
        # Pipelined transfer does not support context parallelism.
        for pieces in ((None,) if gen[0] == "helix" else (None, 1, 3))
    ],
)
def test_draft_heads_keep_their_whole_window(ctx, gen, total_heads, piece_pages):
    """A standalone draft head moves every page of its window, head by head, into HND planes.

    Pipelined pieces send a multi-page entry with the piece that completes it.
    """
    roles = ("key", "value")
    ctx_kind, ctx_size = ctx
    gen_kind, gen_size = gen
    ctx_heads = max(1, total_heads // ctx_size)
    for num_pages in range(1, 4 * max(ctx_size, gen_size) + 2):
        prompt_len = num_pages * TOKENS_PER_PAGE - 1
        ctx_placement = HEAD_SHARDED_PLACEMENT if ctx_kind == "dkv" else ATTENTION_PLACEMENT
        senders = [
            _paged_rank(
                _rank_info("ctx", tp=ctx_size, tp_rank=r, heads=ctx_heads),
                ctx_placement,
                roles=roles,
                heads=ctx_heads,
                num_slots=num_pages + 2,
                pool_id=r,
                pages_per_entry=ctx_size if ctx_kind == "dkv" else 1,
            )
            for r in range(ctx_size)
        ]
        src_tables = {s.info.instance_rank: _table(s, num_pages) for s in senders}
        for sender in senders:
            table = src_tables[sender.info.instance_rank]
            _fill(sender, table, num_pages, len(roles), ctx_heads, total_heads)
        if gen_kind == "helix":
            gen_pages_per_entry = gen_size
            gen_heads = max(1, total_heads // gen_size)
            infos = [
                _rank_info("gen", tp=1, tp_rank=0, cp=gen_size, cp_rank=h, heads=gen_heads)
                for h in range(gen_size)
            ]
            gen_placement = HEAD_SHARDED_PLACEMENT
        else:
            gen_pages_per_entry = 1
            gen_heads = total_heads
            infos = [_rank_info("gen", tp=2, tp_rank=1, adp=True, heads=gen_heads)]
            gen_placement = ATTENTION_PLACEMENT
        for info in infos:
            receiver = _paged_rank(
                info,
                gen_placement,
                roles=roles,
                heads=gen_heads,
                num_slots=num_pages + 2,
                pool_id=100,
                pages_per_entry=gen_pages_per_entry,
            )
            dst_table = _table(receiver, num_pages)
            pieces = _pieces(num_pages, piece_pages) if piece_pages else None
            _replay(senders, receiver, src_tables, dst_table, prompt_len, pieces)
            _check(receiver, dst_table, num_pages, len(roles), gen_heads, total_heads)
            expected = _expected_bytes(receiver, dst_table, prompt_len)
            assert receiver.writes.sum() == expected.expected_write


def test_registration_rejects_dkv_pages_that_no_connected_sender_holds():
    """A Helix receiver with TP2 connects to half of a DKV4 group but needs pages of all four."""
    sender = _paged_rank(
        _rank_info("ctx", tp=4, tp_rank=0, mla=True),
        DKV_PLACEMENT,
        roles=("key",),
        heads=1,
        num_slots=4,
        pool_id=0,
    )
    receiver = _paged_rank(
        _rank_info("gen", tp=2, tp_rank=0, cp=2, cp_rank=0, mla=True),
        ATTENTION_PLACEMENT,
        roles=("key",),
        heads=1,
        num_slots=4,
        pool_id=1,
    )
    registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
    with pytest.raises(ValueError, match="hold no copy of pages 2 mod 4"):
        registrar.register("gen", 0, receiver.info)
    receiver_registrar = PeerRegistrar(receiver.info, KVRegionExtractorV1(receiver.table))
    with pytest.raises(ValueError, match="hold no copy of pages 2 mod 4"):
        receiver_registrar.validate_peer(sender.info, as_sender=False)


def _state_rank(info: RankInfo, placement: Placement, *, heads: int, pool_id: int) -> Rank:
    """One recurrent layer: a head-sharded state and a side buffer that every rank holds."""
    state_bytes = heads * 16
    group = MambaLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(0, 0)],
        pool_views=[
            PoolView(
                pool_idx=0,
                buffer_entries=np.array([(0, 0, state_bytes)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"ssm_state"}),
                mapper_kind=MapperKind.INDEXED,
                bytes_per_layer=state_bytes,
                bytes_per_head=16,
            ),
            PoolView(
                pool_idx=0,
                buffer_entries=np.array([(0, state_bytes, 8)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"side_state"}),
                mapper_kind=MapperKind.REPLICATED,
                bytes_per_layer=8,
            ),
        ],
        placement=placement,
    )
    pool = PhysicalPool(
        base_address=(pool_id + 1) * _POOL_STRIDE, slot_bytes=state_bytes + 8, num_slots=2
    )
    info.page_table = KVCachePageTable(
        tokens_per_block=TOKENS_PER_PAGE,
        layer_groups=[group],
        pool_groups=[PhysicalPoolGroup(pools=[pool])],
    )
    size = (state_bytes + 8) * 2
    return Rank(info, np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64))


def _state_writes(senders: list[Rank], receiver: Rank) -> list[tuple[int, int, int]]:
    """(sender instance rank, receiver offset, size) of every recurrent-state write."""
    writes = []
    receiver_registrar = PeerRegistrar(receiver.info, KVRegionExtractorV1(receiver.table))
    receiver_registrar.validate_peer(senders[0].info, as_sender=False)
    # The receiver connects to the sender DP group that serves the request.
    connected = receiver_registrar.get_peer_overlap(senders[0].info, senders[0].info.dp_rank).ranks
    for sender in senders:
        if sender.info.instance_rank not in connected:
            continue
        registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
        registrar.register("gen", receiver.info.instance_rank, receiver.info)
        node = object.__new__(Sender)
        node._shutdown = True
        node._sessions_lock = threading.Lock()
        node._registrar = registrar
        chunk = Chunk([np.array([0])], [CacheKind.STATE], TokenRange(0, 8), True)
        task = KVSendTask(chunk, DisaggregatedParams(disagg_request_id=7), 0, 8)
        request = RecvReqInfo(1, "gen", receiver.info.instance_rank, [np.array([1])], 7)
        meta = node._build_kv_write_meta(task, request)
        slot = receiver.table.pool_groups[0].pools[0].slot_bytes
        for dst, size in zip(meta.dst_ptrs, meta.sizes, strict=True):
            writes.append((sender.info.instance_rank, int(dst) - receiver.base - slot, int(size)))
    return writes


def test_helix_attention_dp_sender_writes_replicated_state_once():
    """Context CP ranks that each hold the whole state elect one writer per receiver."""
    senders = [
        _state_rank(
            _rank_info("ctx", tp=2, tp_rank=1, cp=4, cp_rank=c, adp=True),
            REPLICATED_PLACEMENT,
            heads=4,
            pool_id=c,
        )
        for c in range(4)
    ]
    receiver = _state_rank(
        _rank_info("gen", tp=1, tp_rank=0), HEAD_SHARDED_PLACEMENT, heads=4, pool_id=100
    )
    writes = _state_writes(senders, receiver)
    assert sorted((offset, size) for _, offset, size in writes) == [(0, 64), (64, 8)]
    assert len({sender for sender, _, _ in writes}) == 1


def test_every_helix_receiver_gets_the_replicated_side_state():
    """The side buffer reaches every CP rank, not only the one paired with an elected sender."""
    senders = [
        _state_rank(_rank_info("ctx", tp=4, tp_rank=r), HEAD_SHARDED_PLACEMENT, heads=1, pool_id=r)
        for r in range(4)
    ]
    for cp_rank in range(4):
        receiver = _state_rank(
            _rank_info("gen", tp=1, tp_rank=0, cp=4, cp_rank=cp_rank),
            HEAD_SHARDED_PLACEMENT,
            heads=1,
            pool_id=100,
        )
        writes = _state_writes(senders, receiver)
        assert sorted((offset, size) for _, offset, size in writes) == [(0, 16), (16, 8)]
        assert [sender for sender, offset, _ in writes if offset == 0] == [cp_rank]


def test_helix_attention_dp_local_tp_shards_state_over_the_cp_group():
    """``helix_adp_local_tp`` with TP > 1 shards state over each DP group's CP ranks."""
    senders = [
        _state_rank(_rank_info("ctx", tp=4, tp_rank=r), HEAD_SHARDED_PLACEMENT, heads=1, pool_id=r)
        for r in range(4)
    ]
    for cp_rank in range(2):
        receiver = _state_rank(
            _rank_info("gen", tp=2, tp_rank=1, cp=2, cp_rank=cp_rank, adp=True),
            HEAD_SHARDED_PLACEMENT,
            heads=2,
            pool_id=100,
        )
        writes = _state_writes(senders, receiver)
        state = sorted((sender, offset) for sender, offset, size in writes if size == 16)
        assert state == [(2 * cp_rank, 0), (2 * cp_rank + 1, 16)]
        assert sum(1 for _, offset, size in writes if size == 8) == 1


def test_registration_rejects_recurrent_shard_counts_that_do_not_divide():
    """Two state shards cannot pair with three: no shard lies inside one peer shard."""
    sender = _state_rank(
        _rank_info("ctx", tp=2, tp_rank=0), HEAD_SHARDED_PLACEMENT, heads=3, pool_id=0
    )
    receiver = _state_rank(
        _rank_info("gen", tp=1, tp_rank=0, cp=3, cp_rank=0),
        HEAD_SHARDED_PLACEMENT,
        heads=2,
        pool_id=1,
    )
    registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
    with pytest.raises(ValueError, match="head shard counts .* must divide one another"):
        registrar.register("gen", 0, receiver.info)


def test_receiver_rejects_a_single_stage_sender_without_its_draft_layers():
    """A draft layer that the sender lacks never receives KV; extra sender draft layers are fine.

    Two drafters with the same layer count but other layer IDs fail on the receiver. A draft
    layer that only the sender holds, as the reservation layers of a compact stage, passes.
    """
    sender = _paged_rank(
        _rank_info("ctx", tp=1, tp_rank=0),
        ATTENTION_PLACEMENT,
        roles=("key", "value"),
        heads=1,
        num_slots=2,
        pool_id=0,
    )
    receiver = _paged_rank(
        _rank_info("gen", tp=1, tp_rank=0),
        ATTENTION_PLACEMENT,
        roles=("key", "value"),
        heads=1,
        num_slots=2,
        pool_id=1,
    )
    receiver.table.layer_groups[0].local_layers = [LocalLayer(0, 5)]
    receiver_registrar = PeerRegistrar(
        receiver.info, KVRegionExtractorV1(receiver.table), draft_layer_ids=frozenset({0})
    )
    with pytest.raises(ValueError, match=r"sender lacks the draft layers \[5\]"):
        receiver_registrar.validate_peer(sender.info, as_sender=False)
    sender_registrar = PeerRegistrar(
        sender.info, KVRegionExtractorV1(sender.table), draft_layer_ids=frozenset({0})
    )
    sender_registrar.validate_peer(receiver.info, as_sender=True)


def test_registration_rejects_a_placement_that_the_storage_contradicts():
    """A draft head stored over TP only cannot claim a TP x CP head split."""
    sender = _paged_rank(
        _rank_info("ctx", tp=2, tp_rank=0, heads=4),
        ATTENTION_PLACEMENT,
        roles=("key", "value"),
        heads=4,
        num_slots=4,
        pool_id=0,
    )
    receiver = _paged_rank(
        _rank_info("gen", tp=2, tp_rank=0, cp=2, cp_rank=1, heads=4),
        HEAD_SHARDED_PLACEMENT,
        roles=("key", "value"),
        heads=4,
        num_slots=4,
        pool_id=1,
        pages_per_entry=2,
    )
    registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
    with pytest.raises(ValueError, match="fit no common global head count"):
        registrar.register("gen", receiver.info.instance_rank, receiver.info)


def test_registration_rejects_multi_page_entries_of_other_views():
    """Only head-sharded K/V views copy single pages out of a multi-page entry."""
    sender = _paged_rank(
        _rank_info("ctx", tp=2, tp_rank=0, heads=2),
        ATTENTION_PLACEMENT,
        roles=("key", "value"),
        heads=2,
        num_slots=4,
        pool_id=0,
    )
    receiver = _paged_rank(
        _rank_info("gen", tp=1, tp_rank=0, cp=2, cp_rank=0, heads=2),
        HEAD_SHARDED_PLACEMENT,
        roles=("key", "value"),
        heads=2,
        num_slots=4,
        pool_id=1,
        pages_per_entry=2,
    )
    for rank in (sender, receiver):
        rank.table.layer_groups[0].pool_views[0].mapper_kind = MapperKind.REPLICATED
    registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
    with pytest.raises(ValueError, match="several pages per entry.*REPLICATED"):
        registrar.register("gen", receiver.info.instance_rank, receiver.info)


def test_registration_rejects_tp_group_sizes_that_do_not_divide():
    sender = _paged_rank(
        _rank_info("ctx", tp=2, tp_rank=0),
        ATTENTION_PLACEMENT,
        roles=("key", "value"),
        heads=1,
        num_slots=2,
        pool_id=0,
    )
    receiver = _paged_rank(
        _rank_info("gen", tp=3, tp_rank=0),
        ATTENTION_PLACEMENT,
        roles=("key", "value"),
        heads=1,
        num_slots=2,
        pool_id=1,
    )
    registrar = PeerRegistrar(sender.info, KVRegionExtractorV1(sender.table))
    with pytest.raises(ValueError, match="TP group sizes must divide one another"):
        registrar.register("gen", 0, receiver.info)


@pytest.mark.parametrize("dkv_rank", [0, 1])
def test_extent_builders_cover_dkv_and_draft_entries_once(dkv_rank):
    """The transceiver's tables span the global prompt; its pieces send each entry once.

    A DKV2 rank holds every second target page and whole ledger blocks of a draft head, so
    its two groups have different entry counts for the same prompt.
    """
    info = _rank_info("ctx", tp=2, tp_rank=dkv_rank, mla=True)
    groups = [
        AttentionLayerGroup(
            pool_group_idx=0,
            local_layers=[LocalLayer(0, 0)],
            kv_head_num_per_rank=1,
            placement=DKV_PLACEMENT,
        ),
        AttentionLayerGroup(
            pool_group_idx=1,
            local_layers=[LocalLayer(1, 1)],
            kv_head_num_per_rank=1,
            placement=HEAD_SHARDED_PLACEMENT,
        ),
    ]
    info.page_table = KVCachePageTable(
        tokens_per_block=2 * TOKENS_PER_PAGE, layer_groups=groups, pool_groups=[]
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._rank_info = info
    transceiver._page_table = info.page_table
    transceiver._send_reqs = {}
    # The manager's tables hold more slots than the prompt needs.
    transceiver._reuse_adapter = SimpleNamespace(
        get_block_ordinals=lambda req, idx, lg: np.arange(100) + 1000 * idx
    )
    layouts = [info.entry_layout(info.page_table, idx) for idx in range(2)]
    for num_pages in range(1, 9):
        prompt_len = num_pages * TOKENS_PER_PAGE - 1
        req = SimpleNamespace(
            py_request_id=7,
            request_id=7,
            py_disaggregated_params=None,
            py_beam_width=1,
            prompt_len=prompt_len,
            is_generation_only_request=False,
            prepopulated_prompt_len=0,
        )
        whole = transceiver._describe_local(req)
        for table, layout in zip(whole.block_ids_per_layer_groups, layouts):
            assert table.size == layout.num_entries(num_pages)
        sent = [np.zeros(table.size, dtype=np.int64) for table in whole.block_ids_per_layer_groups]
        for start in range(0, prompt_len, TOKENS_PER_PAGE):
            end = min(start + TOKENS_PER_PAGE, prompt_len)
            req.py_last_context_chunk = (start, end)
            req.context_remaining_length = prompt_len - end
            extent = transceiver._build_prefill_extent(req)
            if extent is None:
                continue
            for count, table in zip(sent, extent.local.block_ids_per_layer_groups):
                count += table >= 0
        assert all((count == 1).all() for count in sent), (num_pages, sent)
